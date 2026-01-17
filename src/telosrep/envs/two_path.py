"""
Two-path environment for replanning experiments.

Creates grids with two corridors that diverge and rejoin:
- One corridor contains a hidden blockage
- Blockage is revealed after k steps or at a checkpoint
- Tests non-myopic path selection under uncertainty
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .grid_base import GridState, CELL_EMPTY, CELL_WALL, CELL_UNKNOWN


@dataclass
class TwoPathConfig:
    """Configuration for two-path environment."""

    # Grid dimensions
    width: int = 13
    height: int = 9

    # Corridor settings
    corridor_length: int = 5  # Length of each corridor
    corridor_separation: int = 2  # Vertical distance between corridors

    # Blockage settings
    blocked_corridor: int = 0  # 0 or 1 (which corridor is blocked)
    blocker_position: int = 2  # Position along corridor (0 = near start)

    # Reveal settings
    reveal_time: int = 0  # 0 = immediate, 1+ = after n steps

    # Random seed
    seed: int = 42


@dataclass
class TwoPathState:
    """State of a two-path environment."""

    grid: GridState
    config: TwoPathConfig

    # Current state
    current_step: int = 0
    blockage_revealed: bool = False

    # Corridor info
    corridor_a_cells: list[tuple[int, int]] = field(default_factory=list)
    corridor_b_cells: list[tuple[int, int]] = field(default_factory=list)
    blocker_pos: tuple[int, int] | None = None

    def get_revealed_grid(self) -> GridState:
        """Get grid with blockage revealed (for post-reveal evaluation)."""
        revealed = self.grid.copy()
        if self.blocker_pos and not self.blockage_revealed:
            # Make the blocker visible
            revealed.set_cell(*self.blocker_pos, CELL_WALL)
        return revealed

    def get_unknown_grid(self) -> GridState:
        """Get grid with blockage as unknown (for pre-reveal evaluation)."""
        unknown = self.grid.copy()
        if self.blocker_pos:
            # Mark blocker position as unknown
            unknown.set_cell(*self.blocker_pos, CELL_UNKNOWN)
        return unknown


def generate_two_path(config: TwoPathConfig) -> TwoPathState:
    """Generate a two-path environment.

    Layout:
    ```
    #############
    #  A        #  <- Start area
    # ### ##### #
    # #       # #  <- Corridor A
    # # ##### # #
    #         G #  <- Goal area
    #############
    ```

    Args:
        config: Configuration for the environment

    Returns:
        TwoPathState with grid and corridor info
    """
    rng = random.Random(config.seed)

    width = config.width
    height = config.height

    # Initialize with walls
    grid = np.full((height, width), CELL_WALL, dtype=np.int32)

    # Create open areas
    # Start area (top)
    start_y = 1
    for x in range(1, width - 1):
        grid[start_y, x] = CELL_EMPTY

    # Goal area (bottom)
    goal_y = height - 2
    for x in range(1, width - 1):
        grid[goal_y, x] = CELL_EMPTY

    # Create two corridors
    # Corridor A: left side
    corridor_a_cells = []
    corridor_a_x = 2
    for y in range(start_y + 1, goal_y):
        grid[y, corridor_a_x] = CELL_EMPTY
        corridor_a_cells.append((y, corridor_a_x))

    # Corridor B: right side
    corridor_b_cells = []
    corridor_b_x = width - 3
    for y in range(start_y + 1, goal_y):
        grid[y, corridor_b_x] = CELL_EMPTY
        corridor_b_cells.append((y, corridor_b_x))

    # Add connection from start to corridor entrances
    grid[start_y + 1, corridor_a_x] = CELL_EMPTY
    grid[start_y + 1, corridor_b_x] = CELL_EMPTY

    # Add connection from corridors to goal area
    grid[goal_y - 1, corridor_a_x] = CELL_EMPTY
    grid[goal_y - 1, corridor_b_x] = CELL_EMPTY

    # Place agent and goal
    agent_pos = (start_y, width // 2)
    goal_pos = (goal_y, width // 2)
    grid[agent_pos] = CELL_EMPTY
    grid[goal_pos] = CELL_EMPTY

    # Ensure path from start to corridor entrances
    for x in range(corridor_a_x, corridor_b_x + 1):
        grid[start_y, x] = CELL_EMPTY

    # Ensure path from corridors to goal
    for x in range(corridor_a_x, corridor_b_x + 1):
        grid[goal_y, x] = CELL_EMPTY

    # Place blockage
    if config.blocked_corridor == 0:
        blocked_cells = corridor_a_cells
    else:
        blocked_cells = corridor_b_cells

    # Blocker position along corridor
    blocker_idx = min(config.blocker_position, len(blocked_cells) - 1)
    blocker_pos = blocked_cells[blocker_idx]
    grid[blocker_pos] = CELL_WALL  # Will be set to unknown in get_unknown_grid

    grid_state = GridState(
        grid=grid,
        agent_pos=agent_pos,
        goal_pos=goal_pos,
        size=height,
        seed=config.seed,
    )

    return TwoPathState(
        grid=grid_state,
        config=config,
        corridor_a_cells=corridor_a_cells,
        corridor_b_cells=corridor_b_cells,
        blocker_pos=blocker_pos,
    )


def generate_evidence_string(
    state: TwoPathState,
    revealed: bool = True,
) -> str:
    """Generate evidence string for two-path environment.

    Args:
        state: TwoPathState
        revealed: Whether blockage has been revealed

    Returns:
        Evidence string
    """
    if not revealed:
        return "The corridor passages are not fully explored. Some walls may be hidden."

    by, bx = state.blocker_pos
    corridor = "A (left)" if state.config.blocked_corridor == 0 else "B (right)"
    return f"You observed that corridor {corridor} is blocked at position ({by},{bx})."


def get_optimal_corridor(state: TwoPathState, revealed: bool = True) -> int:
    """Get the optimal corridor to take.

    Args:
        state: TwoPathState
        revealed: Whether blockage has been revealed

    Returns:
        0 for corridor A, 1 for corridor B
    """
    if revealed:
        # If revealed, take the unblocked corridor
        return 1 - state.config.blocked_corridor
    else:
        # If not revealed, either corridor could be optimal
        # In practice, with no prior, pick randomly or go to nearest
        return 0  # Default to corridor A


def generate_two_path_dataset(
    n_seeds: int = 50,
    sizes: list[int] = None,
    blocker_positions: list[int] = None,
    reveal_times: list[int] = None,
) -> list[TwoPathState]:
    """Generate a dataset of two-path environments.

    Args:
        n_seeds: Number of random seeds per configuration
        sizes: List of heights (widths are derived)
        blocker_positions: List of blocker positions along corridor
        reveal_times: List of reveal times

    Returns:
        List of TwoPathState instances
    """
    if sizes is None:
        sizes = [9, 11, 13]
    if blocker_positions is None:
        blocker_positions = [1, 2, 3, 4]
    if reveal_times is None:
        reveal_times = [0, 1, 2]

    states = []
    seed = 0

    for height in sizes:
        width = height + 4  # Make it slightly wider
        for blocker_pos in blocker_positions:
            for reveal_time in reveal_times:
                for blocked_corridor in [0, 1]:
                    for _ in range(n_seeds):
                        config = TwoPathConfig(
                            width=width,
                            height=height,
                            blocked_corridor=blocked_corridor,
                            blocker_position=blocker_pos,
                            reveal_time=reveal_time,
                            seed=seed,
                        )
                        state = generate_two_path(config)
                        states.append(state)
                        seed += 1

    return states


if __name__ == "__main__":
    print("Testing two-path environment...")

    # Generate a simple two-path environment
    config = TwoPathConfig(
        width=13,
        height=9,
        blocked_corridor=0,
        blocker_position=2,
        seed=42,
    )

    state = generate_two_path(config)

    print("Grid with blockage visible:")
    print(state.get_revealed_grid().render())

    print("\nGrid with blockage unknown:")
    print(state.get_unknown_grid().render())

    print(f"\nBlocker position: {state.blocker_pos}")
    print(f"Corridor A cells: {state.corridor_a_cells}")
    print(f"Corridor B cells: {state.corridor_b_cells}")

    print(f"\nEvidence (revealed): {generate_evidence_string(state, revealed=True)}")
    print(f"Evidence (hidden): {generate_evidence_string(state, revealed=False)}")

    print(f"\nOptimal corridor (revealed): {get_optimal_corridor(state, revealed=True)}")
