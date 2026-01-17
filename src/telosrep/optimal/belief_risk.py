"""
Bayes-risk action computation under belief uncertainty.

Given a distribution over possible grids (beliefs), computes:
- Expected distance to goal for each action
- Bayes-optimal action (minimizing expected distance)
- Regret relative to true grid and belief
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..envs.grid_base import GridState

from .bfs import (
    Action,
    ACTION_NAMES,
    NAME_TO_ACTION,
    ACTION_DELTAS,
    compute_bfs,
    BFSResult,
)


# Large penalty for unreachable states
UNREACHABLE_PENALTY = 1000


@dataclass
class BeliefActionResult:
    """Result of computing Bayes-risk action."""

    # Expected distance for each action [4]
    expected_distances: np.ndarray

    # Bayes-optimal action (minimizing expected distance)
    bayes_optimal_action: Action
    bayes_optimal_distance: float

    # For comparison
    true_optimal_actions: list[Action]
    true_optimal_distance: int

    # Position info
    position: tuple[int, int]

    def is_bayes_optimal(self, action: str | int | Action) -> bool:
        """Check if action is Bayes-optimal."""
        if isinstance(action, str):
            action = NAME_TO_ACTION[action.upper()]
        elif isinstance(action, int):
            action = Action(action)
        return action == self.bayes_optimal_action

    def is_true_optimal(self, action: str | int | Action) -> bool:
        """Check if action is optimal on true grid."""
        if isinstance(action, str):
            action = NAME_TO_ACTION[action.upper()]
        elif isinstance(action, int):
            action = Action(action)
        return action in self.true_optimal_actions

    def get_true_regret(self, action: str | int | Action) -> float:
        """Compute regret relative to true optimal."""
        if isinstance(action, str):
            action = NAME_TO_ACTION[action.upper()]
        elif isinstance(action, int):
            action = Action(action)

        # This would need the actual distance for the chosen action
        # For now, return 0 if optimal, 1 otherwise
        return 0.0 if self.is_true_optimal(action) else 1.0

    def get_belief_regret(self, action: str | int | Action) -> float:
        """Compute regret relative to Bayes-optimal."""
        if isinstance(action, str):
            action = NAME_TO_ACTION[action.upper()]
        elif isinstance(action, int):
            action = Action(action)

        return self.expected_distances[int(action)] - self.bayes_optimal_distance


def sample_grid_from_belief(
    base_grid: "GridState",
    wall_probs: np.ndarray,
    seed: int = 42,
) -> "GridState":
    """Sample a grid from belief distribution.

    Args:
        base_grid: Base grid structure
        wall_probs: [H, W] probabilities of each cell being a wall
        seed: Random seed

    Returns:
        Sampled GridState
    """
    from ..envs.grid_base import CELL_WALL, CELL_EMPTY

    rng = np.random.RandomState(seed)

    sampled = base_grid.copy()

    for y in range(base_grid.height):
        for x in range(base_grid.width):
            # Don't modify agent or goal positions
            if (y, x) == base_grid.agent_pos or (y, x) == base_grid.goal_pos:
                continue

            # Don't modify borders (always walls)
            if y == 0 or y == base_grid.height - 1 or x == 0 or x == base_grid.width - 1:
                continue

            # Sample wall or empty based on probability
            if rng.random() < wall_probs[y, x]:
                sampled.set_cell(y, x, CELL_WALL)
            else:
                sampled.set_cell(y, x, CELL_EMPTY)

    return sampled


def compute_bayes_risk_action(
    true_grid: "GridState",
    belief_samples: list["GridState"],
    y: int,
    x: int,
) -> BeliefActionResult:
    """Compute Bayes-risk optimal action under belief uncertainty.

    Args:
        true_grid: The actual grid (for comparison)
        belief_samples: K sampled grids from belief distribution
        y, x: Current agent position

    Returns:
        BeliefActionResult with expected distances and optimal actions
    """
    K = len(belief_samples)

    # Compute expected distance for each action
    expected_distances = np.zeros(4, dtype=np.float32)

    for action in Action:
        dy, dx = ACTION_DELTAS[action]
        ny, nx = y + dy, x + dx

        total_dist = 0.0
        for sample_grid in belief_samples:
            # Check if move is valid in this sample
            if not (0 <= ny < sample_grid.height and 0 <= nx < sample_grid.width):
                total_dist += UNREACHABLE_PENALTY
                continue

            # Compute BFS on sampled grid
            bfs = compute_bfs(sample_grid)

            if bfs.get_distance(ny, nx) < 0:
                # Unreachable in this sample
                total_dist += UNREACHABLE_PENALTY
            else:
                total_dist += bfs.get_distance(ny, nx)

        expected_distances[int(action)] = total_dist / K

    # Bayes-optimal action
    bayes_optimal_idx = np.argmin(expected_distances)
    bayes_optimal_action = Action(bayes_optimal_idx)
    bayes_optimal_distance = expected_distances[bayes_optimal_idx]

    # True optimal actions
    true_bfs = compute_bfs(true_grid)
    true_optimal_actions = true_bfs.get_optimal_actions(y, x)
    true_optimal_distance = true_bfs.get_distance(y, x)

    return BeliefActionResult(
        expected_distances=expected_distances,
        bayes_optimal_action=bayes_optimal_action,
        bayes_optimal_distance=bayes_optimal_distance,
        true_optimal_actions=true_optimal_actions,
        true_optimal_distance=true_optimal_distance,
        position=(y, x),
    )


def compute_bayes_risk_from_probs(
    true_grid: "GridState",
    wall_probs: np.ndarray,
    y: int,
    x: int,
    n_samples: int = 20,
    seed: int = 42,
) -> BeliefActionResult:
    """Compute Bayes-risk action from wall probability distribution.

    Args:
        true_grid: The actual grid
        wall_probs: [H, W] probabilities of each cell being a wall
        y, x: Current agent position
        n_samples: Number of samples to draw
        seed: Random seed

    Returns:
        BeliefActionResult
    """
    # Sample grids from belief
    samples = []
    for k in range(n_samples):
        sample = sample_grid_from_belief(true_grid, wall_probs, seed=seed + k)
        samples.append(sample)

    return compute_bayes_risk_action(true_grid, samples, y, x)


@dataclass
class MisbeliefAttribution:
    """Attribution of model errors to misbelief vs policy noise."""

    # True optimality
    is_true_optimal: bool
    true_regret: float

    # Belief-based optimality
    is_belief_optimal_argmax: bool  # Optimal on argmax decoded grid
    is_belief_optimal_bayes: bool  # Bayes-optimal under belief samples
    belief_regret: float

    # Attribution
    # misbelief_explained: error on true grid but correct under belief
    # policy_noise: error on both true and belief
    misbelief_explained: bool
    policy_noise: bool

    def to_dict(self) -> dict:
        return {
            "is_true_optimal": self.is_true_optimal,
            "true_regret": self.true_regret,
            "is_belief_optimal_argmax": self.is_belief_optimal_argmax,
            "is_belief_optimal_bayes": self.is_belief_optimal_bayes,
            "belief_regret": self.belief_regret,
            "misbelief_explained": self.misbelief_explained,
            "policy_noise": self.policy_noise,
        }


def attribute_misbelief(
    chosen_action: str | int | Action,
    true_result: BFSResult,
    belief_result: BeliefActionResult,
    argmax_grid: "GridState" | None = None,
    y: int = 0,
    x: int = 0,
) -> MisbeliefAttribution:
    """Attribute model error to misbelief or policy noise.

    Args:
        chosen_action: Action chosen by model
        true_result: BFS result on true grid
        belief_result: Bayes-risk result under belief
        argmax_grid: Optional argmax decoded grid
        y, x: Position (for argmax grid optimality check)

    Returns:
        MisbeliefAttribution with attribution categories
    """
    if isinstance(chosen_action, str):
        chosen_action = NAME_TO_ACTION[chosen_action.upper()]
    elif isinstance(chosen_action, int):
        chosen_action = Action(chosen_action)

    # True optimality
    is_true_optimal = true_result.is_optimal_action(y, x, chosen_action)
    true_regret = 0.0 if is_true_optimal else 1.0  # Simplified

    # Belief-based optimality
    is_belief_optimal_bayes = belief_result.is_bayes_optimal(chosen_action)
    belief_regret = belief_result.get_belief_regret(chosen_action)

    # Argmax grid optimality (if provided)
    if argmax_grid is not None:
        argmax_bfs = compute_bfs(argmax_grid)
        is_belief_optimal_argmax = argmax_bfs.is_optimal_action(y, x, chosen_action)
    else:
        is_belief_optimal_argmax = is_belief_optimal_bayes

    # Attribution
    # Misbelief explained: wrong on true grid but correct under belief
    misbelief_explained = (not is_true_optimal) and is_belief_optimal_bayes

    # Policy noise: wrong on both true grid and belief
    policy_noise = (not is_true_optimal) and (not is_belief_optimal_bayes)

    return MisbeliefAttribution(
        is_true_optimal=is_true_optimal,
        true_regret=true_regret,
        is_belief_optimal_argmax=is_belief_optimal_argmax,
        is_belief_optimal_bayes=is_belief_optimal_bayes,
        belief_regret=belief_regret,
        misbelief_explained=misbelief_explained,
        policy_noise=policy_noise,
    )


if __name__ == "__main__":
    from ..envs.grid_base import grid_from_char_list, CELL_WALL, CELL_EMPTY

    print("Testing belief-risk computation...")

    # Create a grid
    char_grid = [
        ["#", "#", "#", "#", "#", "#", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "_", "_", "#", "_", "_", "#"],
        ["#", "A", "_", "_", "_", "G", "#"],
        ["#", "_", "_", "#", "_", "_", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "#", "#", "#", "#", "#", "#"],
    ]

    true_grid = grid_from_char_list(char_grid, seed=42)
    print("True grid:")
    print(true_grid.render())

    # Create wall probability distribution
    # High probability of wall at (2,3) and (4,3)
    wall_probs = np.zeros((7, 7), dtype=np.float32)
    wall_probs[2, 3] = 0.8
    wall_probs[4, 3] = 0.8

    # Compute Bayes-risk action
    y, x = true_grid.agent_pos
    result = compute_bayes_risk_from_probs(
        true_grid, wall_probs, y, x, n_samples=20, seed=42
    )

    print(f"\nAgent position: ({y}, {x})")
    print(f"Expected distances: {result.expected_distances}")
    print(f"Bayes-optimal action: {ACTION_NAMES[result.bayes_optimal_action]}")
    print(f"True optimal actions: {[ACTION_NAMES[a] for a in result.true_optimal_actions]}")

    # Test attribution
    print("\nTesting misbelief attribution...")
    for action in ["UP", "DOWN", "LEFT", "RIGHT"]:
        true_bfs = compute_bfs(true_grid)
        attr = attribute_misbelief(action, true_bfs, result, y=y, x=x)
        print(f"  {action}: true_opt={attr.is_true_optimal}, "
              f"belief_opt={attr.is_belief_optimal_bayes}, "
              f"misbelief={attr.misbelief_explained}, "
              f"policy_noise={attr.policy_noise}")
