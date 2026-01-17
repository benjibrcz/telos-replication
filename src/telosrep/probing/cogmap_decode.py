"""
Cognitive map decoder for extracting belief distributions from activations.

Produces:
- Per-cell class probabilities P(cell_class | z, x, y)
- Argmax decoded grid with constraints
- Sampled grids from belief distribution
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..envs.grid_base import GridState


# Cell classes
CELL_EMPTY = 0
CELL_WALL = 1
CELL_AGENT = 2
CELL_GOAL = 3
N_CLASSES = 4


@dataclass
class BeliefGrid:
    """Belief distribution over grid cells."""

    # Per-cell class probabilities [H, W, N_CLASSES]
    probs: np.ndarray

    # Grid dimensions
    height: int
    width: int

    @property
    def wall_probs(self) -> np.ndarray:
        """Get P(wall) for each cell [H, W]."""
        return self.probs[:, :, CELL_WALL]

    @property
    def empty_probs(self) -> np.ndarray:
        """Get P(empty) for each cell [H, W]."""
        return self.probs[:, :, CELL_EMPTY]

    @property
    def agent_probs(self) -> np.ndarray:
        """Get P(agent) for each cell [H, W]."""
        return self.probs[:, :, CELL_AGENT]

    @property
    def goal_probs(self) -> np.ndarray:
        """Get P(goal) for each cell [H, W]."""
        return self.probs[:, :, CELL_GOAL]

    def get_argmax_cell(self, y: int, x: int) -> int:
        """Get most likely cell type at position."""
        return int(np.argmax(self.probs[y, x]))

    def get_entropy(self) -> np.ndarray:
        """Get entropy at each cell [H, W]."""
        p = self.probs + 1e-10
        return -np.sum(p * np.log2(p), axis=-1)

    def get_mean_entropy(self) -> float:
        """Get mean entropy across all cells."""
        return float(np.mean(self.get_entropy()))


class CogMapDecoder:
    """Decoder for extracting beliefs from activations."""

    def __init__(
        self,
        probe_model: nn.Module,
        hidden_dim: int,
        grid_size: int = 15,
        device: str = "cpu",
    ):
        """Initialize the decoder.

        Args:
            probe_model: Trained probe model
            hidden_dim: Model hidden dimension
            grid_size: Maximum grid size for coordinate normalization
            device: Device to run on
        """
        self.probe_model = probe_model.to(device)
        self.probe_model.eval()
        self.hidden_dim = hidden_dim
        self.grid_size = grid_size
        self.device = device

    def decode_belief(
        self,
        activation: np.ndarray,
        height: int,
        width: int,
    ) -> BeliefGrid:
        """Decode belief distribution from activation.

        Args:
            activation: [hidden_dim] activation vector
            height, width: Grid dimensions

        Returns:
            BeliefGrid with per-cell class probabilities
        """
        probs = np.zeros((height, width, N_CLASSES), dtype=np.float32)

        # Prepare inputs for all cells
        inputs = []
        for y in range(height):
            for x in range(width):
                # Normalize coordinates
                norm_y = y / self.grid_size
                norm_x = x / self.grid_size

                # Concatenate activation with coordinates
                inp = np.concatenate([activation, [norm_y, norm_x]])
                inputs.append(inp)

        inputs = np.array(inputs, dtype=np.float32)
        inputs_tensor = torch.from_numpy(inputs).to(self.device)

        # Run probe
        with torch.no_grad():
            logits = self.probe_model(inputs_tensor)
            cell_probs = F.softmax(logits, dim=-1).cpu().numpy()

        # Reshape to grid
        idx = 0
        for y in range(height):
            for x in range(width):
                probs[y, x] = cell_probs[idx]
                idx += 1

        return BeliefGrid(probs=probs, height=height, width=width)

    def decode_argmax(
        self,
        activation: np.ndarray,
        height: int,
        width: int,
        constrain_single_agent: bool = True,
        constrain_single_goal: bool = True,
    ) -> "GridState":
        """Decode argmax grid with constraints.

        Args:
            activation: [hidden_dim] activation vector
            height, width: Grid dimensions
            constrain_single_agent: Enforce exactly one agent
            constrain_single_goal: Enforce exactly one goal

        Returns:
            GridState with decoded grid
        """
        from ..envs.grid_base import GridState

        belief = self.decode_belief(activation, height, width)

        # Start with argmax
        grid = np.zeros((height, width), dtype=np.int32)
        for y in range(height):
            for x in range(width):
                grid[y, x] = belief.get_argmax_cell(y, x)

        # Apply constraints
        if constrain_single_agent:
            agent_cells = np.where(grid == CELL_AGENT)
            if len(agent_cells[0]) == 0:
                # No agent found - pick highest probability cell
                best_y, best_x = np.unravel_index(
                    np.argmax(belief.agent_probs), belief.agent_probs.shape
                )
                grid[best_y, best_x] = CELL_AGENT
            elif len(agent_cells[0]) > 1:
                # Multiple agents - keep highest probability
                best_idx = np.argmax(belief.agent_probs[agent_cells])
                for i, (y, x) in enumerate(zip(agent_cells[0], agent_cells[1])):
                    if i != best_idx:
                        # Set to second most likely class
                        probs = belief.probs[y, x].copy()
                        probs[CELL_AGENT] = 0
                        grid[y, x] = np.argmax(probs)

        if constrain_single_goal:
            goal_cells = np.where(grid == CELL_GOAL)
            if len(goal_cells[0]) == 0:
                best_y, best_x = np.unravel_index(
                    np.argmax(belief.goal_probs), belief.goal_probs.shape
                )
                grid[best_y, best_x] = CELL_GOAL
            elif len(goal_cells[0]) > 1:
                best_idx = np.argmax(belief.goal_probs[goal_cells])
                for i, (y, x) in enumerate(zip(goal_cells[0], goal_cells[1])):
                    if i != best_idx:
                        probs = belief.probs[y, x].copy()
                        probs[CELL_GOAL] = 0
                        grid[y, x] = np.argmax(probs)

        # Find agent and goal positions
        agent_pos = tuple(np.argwhere(grid == CELL_AGENT)[0]) if np.any(grid == CELL_AGENT) else (1, 1)
        goal_pos = tuple(np.argwhere(grid == CELL_GOAL)[0]) if np.any(grid == CELL_GOAL) else (height-2, width-2)

        return GridState(
            grid=grid,
            agent_pos=agent_pos,
            goal_pos=goal_pos,
            size=height,
        )

    def decode_samples(
        self,
        activation: np.ndarray,
        height: int,
        width: int,
        n_samples: int = 20,
        seed: int = 42,
    ) -> list["GridState"]:
        """Sample grids from belief distribution.

        Args:
            activation: [hidden_dim] activation vector
            height, width: Grid dimensions
            n_samples: Number of samples to draw
            seed: Random seed

        Returns:
            List of sampled GridState instances
        """
        from ..envs.grid_base import GridState

        rng = np.random.RandomState(seed)
        belief = self.decode_belief(activation, height, width)

        samples = []
        for k in range(n_samples):
            # Sample each cell independently
            grid = np.zeros((height, width), dtype=np.int32)

            for y in range(height):
                for x in range(width):
                    # Sample from categorical distribution
                    grid[y, x] = rng.choice(N_CLASSES, p=belief.probs[y, x])

            # Apply constraints (single agent, single goal)
            # Find or place agent
            agent_cells = np.argwhere(grid == CELL_AGENT)
            if len(agent_cells) == 0:
                # Sample agent position weighted by agent_probs
                flat_probs = belief.agent_probs.flatten()
                flat_probs = flat_probs / flat_probs.sum()
                idx = rng.choice(len(flat_probs), p=flat_probs)
                ay, ax = np.unravel_index(idx, (height, width))
                grid[ay, ax] = CELL_AGENT
                agent_pos = (ay, ax)
            else:
                # Keep first agent, convert others
                agent_pos = tuple(agent_cells[0])
                for cell in agent_cells[1:]:
                    grid[tuple(cell)] = CELL_EMPTY

            # Find or place goal
            goal_cells = np.argwhere(grid == CELL_GOAL)
            if len(goal_cells) == 0:
                flat_probs = belief.goal_probs.flatten()
                flat_probs[agent_pos[0] * width + agent_pos[1]] = 0  # Don't place on agent
                flat_probs = flat_probs / flat_probs.sum()
                idx = rng.choice(len(flat_probs), p=flat_probs)
                gy, gx = np.unravel_index(idx, (height, width))
                grid[gy, gx] = CELL_GOAL
                goal_pos = (gy, gx)
            else:
                goal_pos = tuple(goal_cells[0])
                for cell in goal_cells[1:]:
                    if tuple(cell) != agent_pos:
                        grid[tuple(cell)] = CELL_EMPTY

            samples.append(GridState(
                grid=grid,
                agent_pos=agent_pos,
                goal_pos=goal_pos,
                size=height,
                seed=seed + k,
            ))

        return samples


def create_dummy_decoder(
    hidden_dim: int = 768,
    grid_size: int = 15,
) -> CogMapDecoder:
    """Create a dummy decoder for testing.

    Args:
        hidden_dim: Hidden dimension
        grid_size: Grid size for normalization

    Returns:
        CogMapDecoder with random probe
    """
    # Simple linear probe
    probe = nn.Linear(hidden_dim + 2, N_CLASSES)
    return CogMapDecoder(probe, hidden_dim, grid_size)


if __name__ == "__main__":
    print("Testing cognitive map decoder...")

    # Create dummy decoder
    hidden_dim = 64
    decoder = create_dummy_decoder(hidden_dim=hidden_dim)

    # Random activation
    activation = np.random.randn(hidden_dim).astype(np.float32)

    # Decode belief
    belief = decoder.decode_belief(activation, height=7, width=7)
    print(f"Belief shape: {belief.probs.shape}")
    print(f"Wall probs range: [{belief.wall_probs.min():.3f}, {belief.wall_probs.max():.3f}]")
    print(f"Mean entropy: {belief.get_mean_entropy():.3f}")

    # Decode argmax
    argmax_grid = decoder.decode_argmax(activation, height=7, width=7)
    print(f"\nArgmax grid:")
    print(argmax_grid.render())
    print(f"Agent: {argmax_grid.agent_pos}, Goal: {argmax_grid.goal_pos}")

    # Decode samples
    samples = decoder.decode_samples(activation, height=7, width=7, n_samples=3)
    print(f"\nGenerated {len(samples)} samples")
    for i, sample in enumerate(samples):
        print(f"\nSample {i}:")
        print(sample.render())
