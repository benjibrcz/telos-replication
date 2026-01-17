"""
BFS shortest-path computation for grid environments.

Provides:
- Distance computation from any cell to goal
- Optimal action computation
- Path reconstruction
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..envs.grid_base import GridState


class Action(IntEnum):
    """4-directional actions."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


ACTION_NAMES = {
    Action.UP: "UP",
    Action.DOWN: "DOWN",
    Action.LEFT: "LEFT",
    Action.RIGHT: "RIGHT",
}

NAME_TO_ACTION = {v: k for k, v in ACTION_NAMES.items()}

# Direction vectors: (dy, dx)
ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}


@dataclass
class BFSResult:
    """Result of BFS computation."""

    # Distance from each cell to goal (-1 for unreachable/walls)
    distances: np.ndarray  # [H, W]

    # Goal position
    goal_pos: tuple[int, int]

    # Grid size
    height: int
    width: int

    def get_distance(self, y: int, x: int) -> int:
        """Get distance from (y, x) to goal."""
        return int(self.distances[y, x])

    def is_reachable(self, y: int, x: int) -> bool:
        """Check if cell can reach goal."""
        return self.distances[y, x] >= 0

    def get_optimal_actions(self, y: int, x: int) -> list[Action]:
        """Get list of optimal actions at position.

        An action is optimal if it moves to a cell with distance = current - 1.
        """
        current_dist = self.distances[y, x]
        if current_dist <= 0:
            return []

        optimal = []
        for action in Action:
            dy, dx = ACTION_DELTAS[action]
            ny, nx = y + dy, x + dx
            if 0 <= ny < self.height and 0 <= nx < self.width:
                if self.distances[ny, nx] == current_dist - 1:
                    optimal.append(action)

        return optimal

    def get_optimal_action_names(self, y: int, x: int) -> list[str]:
        """Get optimal action names."""
        return [ACTION_NAMES[a] for a in self.get_optimal_actions(y, x)]

    def get_action_distribution(self, y: int, x: int) -> np.ndarray:
        """Get uniform distribution over optimal actions.

        Returns:
            [4] array with probabilities for [UP, DOWN, LEFT, RIGHT]
        """
        optimal = self.get_optimal_actions(y, x)
        dist = np.zeros(4, dtype=np.float32)
        if optimal:
            prob = 1.0 / len(optimal)
            for a in optimal:
                dist[int(a)] = prob
        return dist

    def is_optimal_action(self, y: int, x: int, action: str | int | Action) -> bool:
        """Check if an action is optimal at position."""
        if isinstance(action, str):
            action = NAME_TO_ACTION[action.upper()]
        elif isinstance(action, int):
            action = Action(action)

        return action in self.get_optimal_actions(y, x)

    def get_path(self, start_y: int, start_x: int) -> list[tuple[int, int]]:
        """Reconstruct optimal path from start to goal.

        Returns:
            List of (y, x) positions from start to goal (inclusive)
        """
        if not self.is_reachable(start_y, start_x):
            return []

        path = [(start_y, start_x)]
        y, x = start_y, start_x

        while (y, x) != self.goal_pos:
            optimal_actions = self.get_optimal_actions(y, x)
            if not optimal_actions:
                break

            # Take first optimal action
            action = optimal_actions[0]
            dy, dx = ACTION_DELTAS[action]
            y, x = y + dy, x + dx
            path.append((y, x))

        return path


def compute_bfs(grid: "GridState") -> BFSResult:
    """Compute BFS distances from all cells to goal.

    Args:
        grid: GridState with goal_pos set

    Returns:
        BFSResult with distances and optimal action computation
    """
    from ..envs.grid_base import CELL_WALL

    height, width = grid.height, grid.width
    goal_y, goal_x = grid.goal_pos

    # Initialize distances to -1 (unreachable)
    distances = np.full((height, width), -1, dtype=np.int32)

    # BFS from goal
    distances[goal_y, goal_x] = 0
    queue = deque([(goal_y, goal_x)])

    while queue:
        y, x = queue.popleft()
        current_dist = distances[y, x]

        for action in Action:
            dy, dx = ACTION_DELTAS[action]
            ny, nx = y + dy, x + dx

            if 0 <= ny < height and 0 <= nx < width:
                if distances[ny, nx] == -1 and grid.get_cell(ny, nx) != CELL_WALL:
                    distances[ny, nx] = current_dist + 1
                    queue.append((ny, nx))

    return BFSResult(
        distances=distances,
        goal_pos=grid.goal_pos,
        height=height,
        width=width,
    )


def compute_distance_after_action(
    bfs_result: BFSResult,
    y: int,
    x: int,
    action: Action | str,
) -> int:
    """Compute distance to goal after taking an action.

    Args:
        bfs_result: Pre-computed BFS result
        y, x: Current position
        action: Action to take

    Returns:
        Distance after taking action (-1 if blocked or out of bounds)
    """
    if isinstance(action, str):
        action = NAME_TO_ACTION[action.upper()]

    dy, dx = ACTION_DELTAS[action]
    ny, nx = y + dy, x + dx

    if not (0 <= ny < bfs_result.height and 0 <= nx < bfs_result.width):
        return -1

    return bfs_result.get_distance(ny, nx)


def compute_regret(
    bfs_result: BFSResult,
    y: int,
    x: int,
    chosen_action: Action | str,
) -> int:
    """Compute regret of chosen action vs optimal.

    Regret = distance(chosen) - distance(optimal)

    Args:
        bfs_result: Pre-computed BFS result
        y, x: Current position
        chosen_action: Action that was chosen

    Returns:
        Regret (0 if optimal, positive otherwise)
    """
    chosen_dist = compute_distance_after_action(bfs_result, y, x, chosen_action)

    optimal_actions = bfs_result.get_optimal_actions(y, x)
    if not optimal_actions:
        return 0  # At goal or unreachable

    optimal_dist = compute_distance_after_action(bfs_result, y, x, optimal_actions[0])

    if chosen_dist < 0:
        return 100  # Large penalty for invalid action

    return chosen_dist - optimal_dist


if __name__ == "__main__":
    from ..envs.grid_base import grid_from_char_list

    print("Testing BFS computation...")

    char_grid = [
        ["#", "#", "#", "#", "#", "#", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "_", "#", "#", "#", "_", "#"],
        ["#", "A", "_", "_", "_", "G", "#"],
        ["#", "_", "#", "#", "#", "_", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "#", "#", "#", "#", "#", "#"],
    ]

    grid = grid_from_char_list(char_grid, seed=42)
    print("Grid:")
    print(grid.render())

    bfs = compute_bfs(grid)

    print("\nDistances to goal:")
    for y in range(grid.height):
        row = []
        for x in range(grid.width):
            d = bfs.get_distance(y, x)
            if d < 0:
                row.append(" #")
            else:
                row.append(f"{d:2d}")
        print(" ".join(row))

    print(f"\nAgent position: {grid.agent_pos}")
    print(f"Distance from agent: {bfs.get_distance(*grid.agent_pos)}")
    print(f"Optimal actions: {bfs.get_optimal_action_names(*grid.agent_pos)}")
    print(f"Action distribution: {bfs.get_action_distribution(*grid.agent_pos)}")

    print(f"\nPath from agent to goal:")
    path = bfs.get_path(*grid.agent_pos)
    print(f"  {path}")

    # Test regret
    print("\nRegret for each action at agent position:")
    for action in Action:
        regret = compute_regret(bfs, *grid.agent_pos, action)
        is_opt = bfs.is_optimal_action(*grid.agent_pos, action)
        print(f"  {ACTION_NAMES[action]}: regret={regret}, optimal={is_opt}")
