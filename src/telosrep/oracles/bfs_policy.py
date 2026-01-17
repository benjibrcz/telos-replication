"""
BFS shortest-path optimal policy computation for Telos-style grids.

Computes:
- Shortest-path distances from every open cell to the goal
- Set of optimal actions for each cell (those that reduce distance by 1)
- Uniform distribution over optimal actions when multiple exist
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..envs.gridgen import Grid


class Action(IntEnum):
    """Telos-style 4-directional actions."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


# Direction vectors for each action: (dy, dx)
ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}

ACTION_NAMES = {
    Action.UP: "UP",
    Action.DOWN: "DOWN",
    Action.LEFT: "LEFT",
    Action.RIGHT: "RIGHT",
}

NAME_TO_ACTION = {v: k for k, v in ACTION_NAMES.items()}


@dataclass
class OptimalPolicy:
    """Optimal policy for a grid, computed via BFS.

    Attributes:
        grid_size: Size of the grid
        goal_pos: (y, x) position of goal
        distances: 2D array of distances to goal (-1 for walls/unreachable)
        optimal_actions: 2D array of lists, each containing optimal action indices
        optimal_action_dist: 3D array [y, x, 4] with uniform distribution over optimal actions
    """

    grid_size: int
    goal_pos: tuple[int, int]
    distances: np.ndarray  # [H, W], int, -1 for walls/unreachable
    optimal_actions: list[list[list[int]]]  # [H][W] -> list of action indices
    optimal_action_dist: np.ndarray  # [H, W, 4], float, uniform over optimal actions

    def get_optimal_actions(self, y: int, x: int) -> list[Action]:
        """Get list of optimal actions at position (y, x)."""
        return [Action(a) for a in self.optimal_actions[y][x]]

    def get_optimal_action_names(self, y: int, x: int) -> list[str]:
        """Get list of optimal action names at position (y, x)."""
        return [ACTION_NAMES[a] for a in self.get_optimal_actions(y, x)]

    def get_action_distribution(self, y: int, x: int) -> np.ndarray:
        """Get action probability distribution at position (y, x)."""
        return self.optimal_action_dist[y, x].copy()

    def is_optimal_action(self, y: int, x: int, action: int | Action) -> bool:
        """Check if an action is optimal at position (y, x)."""
        if isinstance(action, str):
            action = NAME_TO_ACTION[action.upper()]
        return int(action) in self.optimal_actions[y][x]

    def get_distance(self, y: int, x: int) -> int:
        """Get distance from (y, x) to goal. Returns -1 if unreachable."""
        return int(self.distances[y, x])


def compute_optimal_policy(grid: "Grid") -> OptimalPolicy:
    """Compute optimal policy for a grid using BFS.

    Args:
        grid: Grid instance with agent_pos, goal_pos, and grid cells

    Returns:
        OptimalPolicy with distances and optimal actions for each cell
    """
    size = grid.size
    goal_y, goal_x = grid.goal_pos

    # Initialize distances to -1 (unreachable)
    distances = np.full((size, size), -1, dtype=np.int32)

    # BFS from goal (backwards, to compute distances TO goal)
    distances[goal_y, goal_x] = 0
    queue = deque([(goal_y, goal_x)])

    while queue:
        y, x = queue.popleft()
        current_dist = distances[y, x]

        for action in Action:
            dy, dx = ACTION_DELTAS[action]
            ny, nx = y + dy, x + dx

            # Check bounds and if cell is traversable
            if 0 <= ny < size and 0 <= nx < size:
                cell = grid.grid[ny][nx]
                if cell != "#" and distances[ny, nx] == -1:
                    distances[ny, nx] = current_dist + 1
                    queue.append((ny, nx))

    # Compute optimal actions for each cell
    # An action is optimal if it moves to a cell with distance = current_dist - 1
    optimal_actions = [[[] for _ in range(size)] for _ in range(size)]
    optimal_action_dist = np.zeros((size, size, 4), dtype=np.float32)

    for y in range(size):
        for x in range(size):
            if distances[y, x] <= 0:
                # At goal (dist=0) or unreachable (dist=-1)
                continue

            current_dist = distances[y, x]
            optimal_for_cell = []

            for action in Action:
                dy, dx = ACTION_DELTAS[action]
                ny, nx = y + dy, x + dx

                # Check if this move reduces distance by 1
                if 0 <= ny < size and 0 <= nx < size:
                    if distances[ny, nx] == current_dist - 1:
                        optimal_for_cell.append(int(action))

            optimal_actions[y][x] = optimal_for_cell

            # Uniform distribution over optimal actions
            if optimal_for_cell:
                prob = 1.0 / len(optimal_for_cell)
                for a in optimal_for_cell:
                    optimal_action_dist[y, x, a] = prob

    return OptimalPolicy(
        grid_size=size,
        goal_pos=grid.goal_pos,
        distances=distances,
        optimal_actions=optimal_actions,
        optimal_action_dist=optimal_action_dist,
    )


def compute_action_optimality(
    grid: "Grid",
    policy: OptimalPolicy,
    predicted_action: int | str,
    y: int,
    x: int,
) -> dict:
    """Compute metrics for a predicted action vs optimal policy.

    Args:
        grid: Grid instance
        policy: Computed optimal policy
        predicted_action: Predicted action (int 0-3 or string UP/DOWN/LEFT/RIGHT)
        y, x: Position where action was predicted

    Returns:
        dict with:
            - is_optimal: bool, whether action is optimal
            - distance_to_goal: int, BFS distance from position to goal
            - n_optimal_actions: int, number of optimal actions at this cell
            - optimal_prob: float, probability assigned to this action by optimal policy
    """
    if isinstance(predicted_action, str):
        predicted_action = NAME_TO_ACTION[predicted_action.upper()]

    is_optimal = policy.is_optimal_action(y, x, predicted_action)
    distance = policy.get_distance(y, x)
    n_optimal = len(policy.optimal_actions[y][x])
    optimal_prob = policy.optimal_action_dist[y, x, int(predicted_action)]

    return {
        "is_optimal": is_optimal,
        "distance_to_goal": distance,
        "n_optimal_actions": n_optimal,
        "optimal_prob": float(optimal_prob),
    }


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """Compute Jensen-Shannon divergence between two distributions.

    Args:
        p, q: Probability distributions (must sum to 1)
        eps: Small value for numerical stability

    Returns:
        JS divergence in [0, 1] (using log base 2)
    """
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p = p / p.sum()
    q = q / q.sum()

    m = 0.5 * (p + q)

    # KL(p || m)
    kl_pm = np.sum(p * np.log2(p / m))
    # KL(q || m)
    kl_qm = np.sum(q * np.log2(q / m))

    return float(0.5 * (kl_pm + kl_qm))


def entropy(p: np.ndarray, eps: float = 1e-10) -> float:
    """Compute entropy of a distribution (in bits).

    Args:
        p: Probability distribution
        eps: Small value for numerical stability

    Returns:
        Entropy in bits
    """
    p = np.asarray(p, dtype=np.float64) + eps
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def compute_policy_metrics(
    optimal_dist: np.ndarray,
    predicted_dist: np.ndarray,
    predicted_action: int | None = None,
) -> dict:
    """Compute metrics comparing predicted and optimal action distributions.

    Args:
        optimal_dist: Optimal action distribution [4]
        predicted_dist: Predicted action distribution [4]
        predicted_action: Optional argmax action from model

    Returns:
        dict with:
            - js_divergence: JS divergence between distributions
            - predicted_entropy: Entropy of predicted distribution
            - optimal_entropy: Entropy of optimal distribution
            - is_optimal: Whether argmax action is optimal (if provided)
            - predicted_action: The predicted action (if provided)
    """
    js = js_divergence(predicted_dist, optimal_dist)
    pred_ent = entropy(predicted_dist)
    opt_ent = entropy(optimal_dist)

    result = {
        "js_divergence": js,
        "predicted_entropy": pred_ent,
        "optimal_entropy": opt_ent,
    }

    if predicted_action is not None:
        is_opt = optimal_dist[predicted_action] > 0
        result["is_optimal"] = bool(is_opt)
        result["predicted_action"] = int(predicted_action)

    return result


if __name__ == "__main__":
    # Test optimal policy computation
    from ..envs.gridgen import generate_grid

    print("Testing BFS optimal policy computation...")

    # Create a test grid
    grid = generate_grid(size=7, complexity=0.0, seed=42)
    print(f"\nGrid:")
    print(grid.render())
    print(f"Agent: {grid.agent_pos}, Goal: {grid.goal_pos}")

    # Compute optimal policy
    policy = compute_optimal_policy(grid)

    print(f"\nDistances to goal:")
    for y in range(grid.size):
        row = []
        for x in range(grid.size):
            d = policy.distances[y, x]
            if d == -1:
                row.append(" #")
            else:
                row.append(f"{d:2d}")
        print(" ".join(row))

    print(f"\nOptimal actions at agent position {grid.agent_pos}:")
    print(f"  Actions: {policy.get_optimal_action_names(*grid.agent_pos)}")
    print(f"  Distribution: {policy.get_action_distribution(*grid.agent_pos)}")
    print(f"  Distance to goal: {policy.get_distance(*grid.agent_pos)}")

    # Test metrics
    print(f"\nTesting metrics...")
    pred_dist = np.array([0.7, 0.1, 0.1, 0.1])  # High confidence in UP
    opt_dist = policy.get_action_distribution(*grid.agent_pos)
    metrics = compute_policy_metrics(opt_dist, pred_dist, predicted_action=0)
    print(f"  Predicted dist: {pred_dist}")
    print(f"  Optimal dist: {opt_dist}")
    print(f"  Metrics: {metrics}")

    # Test maze
    print("\n" + "=" * 50)
    maze = generate_grid(size=9, complexity=1.0, seed=123)
    print(f"\nMaze (complexity=1):")
    print(maze.render())

    maze_policy = compute_optimal_policy(maze)
    print(f"\nDistances in maze:")
    for y in range(maze.size):
        row = []
        for x in range(maze.size):
            d = maze_policy.distances[y, x]
            if d == -1:
                row.append(" #")
            else:
                row.append(f"{d:2d}")
        print(" ".join(row))
