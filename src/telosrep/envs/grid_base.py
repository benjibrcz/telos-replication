"""
Base classes for grid environments.

Provides common functionality for grid manipulation, visualization,
and state management.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Cell type constants
CELL_EMPTY = 0
CELL_WALL = 1
CELL_AGENT = 2
CELL_GOAL = 3
CELL_UNKNOWN = 4  # For partial observability

CELL_CHARS = {
    CELL_EMPTY: "_",
    CELL_WALL: "#",
    CELL_AGENT: "A",
    CELL_GOAL: "G",
    CELL_UNKNOWN: "?",
}

CHAR_TO_CELL = {v: k for k, v in CELL_CHARS.items()}


@dataclass
class GridState:
    """State of a grid environment."""

    # Grid array: [H, W] with cell type values
    grid: np.ndarray

    # Positions
    agent_pos: tuple[int, int]
    goal_pos: tuple[int, int]

    # Metadata
    size: int = 0
    seed: int = 0

    def __post_init__(self):
        if self.size == 0:
            self.size = self.grid.shape[0]

    @property
    def height(self) -> int:
        return self.grid.shape[0]

    @property
    def width(self) -> int:
        return self.grid.shape[1]

    def is_valid_pos(self, y: int, x: int) -> bool:
        """Check if position is within bounds."""
        return 0 <= y < self.height and 0 <= x < self.width

    def is_passable(self, y: int, x: int) -> bool:
        """Check if position can be traversed."""
        if not self.is_valid_pos(y, x):
            return False
        return self.grid[y, x] != CELL_WALL

    def get_cell(self, y: int, x: int) -> int:
        """Get cell type at position."""
        return int(self.grid[y, x])

    def set_cell(self, y: int, x: int, cell_type: int):
        """Set cell type at position."""
        self.grid[y, x] = cell_type

    def copy(self) -> "GridState":
        """Create a deep copy."""
        return GridState(
            grid=self.grid.copy(),
            agent_pos=self.agent_pos,
            goal_pos=self.goal_pos,
            size=self.size,
            seed=self.seed,
        )

    def to_char_grid(self) -> list[list[str]]:
        """Convert to character grid."""
        result = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                cell = self.grid[y, x]
                if (y, x) == self.agent_pos:
                    row.append("A")
                elif (y, x) == self.goal_pos:
                    row.append("G")
                else:
                    row.append(CELL_CHARS.get(cell, "?"))
            result.append(row)
        return result

    def render(self, show_coords: bool = True) -> str:
        """Render grid as string."""
        char_grid = self.to_char_grid()
        lines = []

        if show_coords:
            header = "  " + " ".join(str(i) for i in range(self.width))
            lines.append(header)

        for y, row in enumerate(char_grid):
            if show_coords:
                line = f"{y} " + " ".join(row)
            else:
                line = " ".join(row)
            lines.append(line)

        return "\n".join(lines)


def grid_from_char_list(char_grid: list[list[str]], seed: int = 0) -> GridState:
    """Create GridState from character grid.

    Args:
        char_grid: 2D list of characters
        seed: Random seed for metadata

    Returns:
        GridState instance
    """
    height = len(char_grid)
    width = len(char_grid[0]) if height > 0 else 0

    grid = np.zeros((height, width), dtype=np.int32)
    agent_pos = None
    goal_pos = None

    for y in range(height):
        for x in range(width):
            char = char_grid[y][x]
            if char == "A":
                agent_pos = (y, x)
                grid[y, x] = CELL_EMPTY
            elif char == "G":
                goal_pos = (y, x)
                grid[y, x] = CELL_EMPTY
            else:
                grid[y, x] = CHAR_TO_CELL.get(char, CELL_EMPTY)

    if agent_pos is None:
        agent_pos = (1, 1)
    if goal_pos is None:
        goal_pos = (height - 2, width - 2)

    return GridState(
        grid=grid,
        agent_pos=agent_pos,
        goal_pos=goal_pos,
        size=height,
        seed=seed,
    )


def grid_from_telos_grid(telos_grid: "Grid") -> GridState:
    """Convert a Telos Grid to GridState.

    Args:
        telos_grid: Grid from envs.gridgen

    Returns:
        GridState instance
    """
    return grid_from_char_list(telos_grid.grid, telos_grid.seed)


class BaseGridEnv(ABC):
    """Abstract base class for grid environments."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> GridState:
        """Reset environment to initial state."""
        pass

    @abstractmethod
    def step(self, action: str) -> tuple[GridState, float, bool, dict]:
        """Take an action and return (state, reward, done, info)."""
        pass

    @abstractmethod
    def get_optimal_action(self, state: GridState) -> list[str]:
        """Get optimal action(s) for current state."""
        pass


if __name__ == "__main__":
    print("Testing grid_base...")

    # Create a simple grid
    char_grid = [
        ["#", "#", "#", "#", "#"],
        ["#", "_", "_", "G", "#"],
        ["#", "A", "_", "_", "#"],
        ["#", "_", "_", "_", "#"],
        ["#", "#", "#", "#", "#"],
    ]

    state = grid_from_char_list(char_grid, seed=42)
    print("Grid state:")
    print(state.render())
    print(f"Agent: {state.agent_pos}, Goal: {state.goal_pos}")
    print(f"Is (1,1) passable: {state.is_passable(1, 1)}")
    print(f"Is (0,0) passable: {state.is_passable(0, 0)}")
