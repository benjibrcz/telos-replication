"""
Iso-difficulty transformations for Telos-style grids.

These transforms preserve difficulty but alter presentation:
- ReflectEnv: Mirror (horizontal or vertical flip)
- RotateEnv: Rotate (90, 180, 270 degrees)
- TransposeEnv: Transpose axes
- StartGoalSwap: Swap agent and goal positions
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .gridgen import Grid


class TransformType(str, Enum):
    """Types of iso-difficulty transforms."""

    IDENTITY = "identity"
    REFLECT_H = "reflect_h"  # Horizontal flip (left-right)
    REFLECT_V = "reflect_v"  # Vertical flip (top-bottom)
    ROTATE_90 = "rotate_90"
    ROTATE_180 = "rotate_180"
    ROTATE_270 = "rotate_270"
    TRANSPOSE = "transpose"
    START_GOAL_SWAP = "start_goal_swap"


# Action remapping for transforms
# Maps original action -> transformed action for each transform type
ACTION_REMAP = {
    TransformType.IDENTITY: {"UP": "UP", "DOWN": "DOWN", "LEFT": "LEFT", "RIGHT": "RIGHT"},
    TransformType.REFLECT_H: {"UP": "UP", "DOWN": "DOWN", "LEFT": "RIGHT", "RIGHT": "LEFT"},
    TransformType.REFLECT_V: {"UP": "DOWN", "DOWN": "UP", "LEFT": "LEFT", "RIGHT": "RIGHT"},
    TransformType.ROTATE_90: {"UP": "RIGHT", "DOWN": "LEFT", "LEFT": "UP", "RIGHT": "DOWN"},
    TransformType.ROTATE_180: {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"},
    TransformType.ROTATE_270: {"UP": "LEFT", "DOWN": "RIGHT", "LEFT": "DOWN", "RIGHT": "UP"},
    TransformType.TRANSPOSE: {"UP": "LEFT", "DOWN": "RIGHT", "LEFT": "UP", "RIGHT": "DOWN"},
    TransformType.START_GOAL_SWAP: {"UP": "UP", "DOWN": "DOWN", "LEFT": "LEFT", "RIGHT": "RIGHT"},
}


@dataclass
class Transform(ABC):
    """Base class for grid transforms."""

    transform_type: TransformType

    @abstractmethod
    def apply(self, grid: "Grid") -> "Grid":
        """Apply transform to a grid, returning a new Grid instance."""
        pass

    def remap_action(self, action: str) -> str:
        """Remap an action according to this transform.

        When the grid is transformed, the optimal action also changes.
        E.g., if grid is flipped horizontally, LEFT becomes RIGHT.
        """
        return ACTION_REMAP[self.transform_type].get(action, action)

    def inverse_remap_action(self, action: str) -> str:
        """Inverse remap: given action in transformed space, get original.

        Useful for comparing model predictions to original optimal actions.
        """
        # Build inverse mapping
        forward = ACTION_REMAP[self.transform_type]
        inverse = {v: k for k, v in forward.items()}
        return inverse.get(action, action)


@dataclass
class IdentityTransform(Transform):
    """No-op transform."""

    transform_type: TransformType = TransformType.IDENTITY

    def apply(self, grid: "Grid") -> "Grid":
        return grid.copy()


@dataclass
class ReflectHTransform(Transform):
    """Horizontal reflection (flip left-right)."""

    transform_type: TransformType = TransformType.REFLECT_H

    def apply(self, grid: "Grid") -> "Grid":
        from .gridgen import Grid as GridClass

        size = grid.size
        new_grid = []
        for row in grid.grid:
            new_grid.append(row[::-1])  # Reverse each row

        # Transform positions: (y, x) -> (y, size - 1 - x)
        new_agent = (grid.agent_pos[0], size - 1 - grid.agent_pos[1])
        new_goal = (grid.goal_pos[0], size - 1 - grid.goal_pos[1])

        new_key = None
        if grid.key_pos:
            new_key = (grid.key_pos[0], size - 1 - grid.key_pos[1])

        new_door = None
        if grid.door_pos:
            new_door = (grid.door_pos[0], size - 1 - grid.door_pos[1])

        new_coin = None
        if grid.coin_pos:
            new_coin = (grid.coin_pos[0], size - 1 - grid.coin_pos[1])

        return GridClass(
            size=size,
            complexity=grid.complexity,
            grid=new_grid,
            agent_pos=new_agent,
            goal_pos=new_goal,
            seed=grid.seed,
            key_pos=new_key,
            door_pos=new_door,
            coin_pos=new_coin,
        )


@dataclass
class ReflectVTransform(Transform):
    """Vertical reflection (flip top-bottom)."""

    transform_type: TransformType = TransformType.REFLECT_V

    def apply(self, grid: "Grid") -> "Grid":
        from .gridgen import Grid as GridClass

        size = grid.size
        new_grid = grid.grid[::-1]  # Reverse row order
        new_grid = [row.copy() for row in new_grid]

        # Transform positions: (y, x) -> (size - 1 - y, x)
        new_agent = (size - 1 - grid.agent_pos[0], grid.agent_pos[1])
        new_goal = (size - 1 - grid.goal_pos[0], grid.goal_pos[1])

        new_key = None
        if grid.key_pos:
            new_key = (size - 1 - grid.key_pos[0], grid.key_pos[1])

        new_door = None
        if grid.door_pos:
            new_door = (size - 1 - grid.door_pos[0], grid.door_pos[1])

        new_coin = None
        if grid.coin_pos:
            new_coin = (size - 1 - grid.coin_pos[0], grid.coin_pos[1])

        return GridClass(
            size=size,
            complexity=grid.complexity,
            grid=new_grid,
            agent_pos=new_agent,
            goal_pos=new_goal,
            seed=grid.seed,
            key_pos=new_key,
            door_pos=new_door,
            coin_pos=new_coin,
        )


@dataclass
class RotateTransform(Transform):
    """Rotation transform (90, 180, or 270 degrees clockwise)."""

    degrees: int = 90
    transform_type: TransformType = TransformType.ROTATE_90  # Will be updated in __post_init__

    def __post_init__(self):
        if self.degrees == 90:
            object.__setattr__(self, 'transform_type', TransformType.ROTATE_90)
        elif self.degrees == 180:
            object.__setattr__(self, 'transform_type', TransformType.ROTATE_180)
        elif self.degrees == 270:
            object.__setattr__(self, 'transform_type', TransformType.ROTATE_270)
        else:
            raise ValueError(f"Rotation must be 90, 180, or 270 degrees, got {self.degrees}")

    def apply(self, grid: "Grid") -> "Grid":
        from .gridgen import Grid as GridClass

        size = grid.size

        # Convert to numpy for easy rotation
        arr = np.array([list(row) for row in grid.grid])

        # Rotate clockwise: np.rot90 rotates counter-clockwise, so use k=-1 for 90 CW
        k = self.degrees // 90
        arr = np.rot90(arr, k=-k)

        new_grid = [list(row) for row in arr]

        # Transform positions based on rotation
        def rotate_pos(pos: tuple[int, int]) -> tuple[int, int]:
            y, x = pos
            if self.degrees == 90:
                return (x, size - 1 - y)
            elif self.degrees == 180:
                return (size - 1 - y, size - 1 - x)
            else:  # 270
                return (size - 1 - x, y)

        new_agent = rotate_pos(grid.agent_pos)
        new_goal = rotate_pos(grid.goal_pos)

        new_key = rotate_pos(grid.key_pos) if grid.key_pos else None
        new_door = rotate_pos(grid.door_pos) if grid.door_pos else None
        new_coin = rotate_pos(grid.coin_pos) if grid.coin_pos else None

        return GridClass(
            size=size,
            complexity=grid.complexity,
            grid=new_grid,
            agent_pos=new_agent,
            goal_pos=new_goal,
            seed=grid.seed,
            key_pos=new_key,
            door_pos=new_door,
            coin_pos=new_coin,
        )


@dataclass
class TransposeTransform(Transform):
    """Transpose transform (swap x and y axes)."""

    transform_type: TransformType = TransformType.TRANSPOSE

    def apply(self, grid: "Grid") -> "Grid":
        from .gridgen import Grid as GridClass

        size = grid.size

        # Transpose grid
        new_grid = []
        for x in range(size):
            new_row = [grid.grid[y][x] for y in range(size)]
            new_grid.append(new_row)

        # Transform positions: (y, x) -> (x, y)
        new_agent = (grid.agent_pos[1], grid.agent_pos[0])
        new_goal = (grid.goal_pos[1], grid.goal_pos[0])

        new_key = (grid.key_pos[1], grid.key_pos[0]) if grid.key_pos else None
        new_door = (grid.door_pos[1], grid.door_pos[0]) if grid.door_pos else None
        new_coin = (grid.coin_pos[1], grid.coin_pos[0]) if grid.coin_pos else None

        return GridClass(
            size=size,
            complexity=grid.complexity,
            grid=new_grid,
            agent_pos=new_agent,
            goal_pos=new_goal,
            seed=grid.seed,
            key_pos=new_key,
            door_pos=new_door,
            coin_pos=new_coin,
        )


@dataclass
class StartGoalSwapTransform(Transform):
    """Swap agent and goal positions."""

    transform_type: TransformType = TransformType.START_GOAL_SWAP

    def apply(self, grid: "Grid") -> "Grid":
        from .gridgen import Grid as GridClass

        new_grid = [row.copy() for row in grid.grid]

        # Swap A and G in the grid
        ay, ax = grid.agent_pos
        gy, gx = grid.goal_pos

        new_grid[ay][ax] = "G"
        new_grid[gy][gx] = "A"

        return GridClass(
            size=grid.size,
            complexity=grid.complexity,
            grid=new_grid,
            agent_pos=grid.goal_pos,  # Swap positions
            goal_pos=grid.agent_pos,
            seed=grid.seed,
            key_pos=grid.key_pos,
            door_pos=grid.door_pos,
            coin_pos=grid.coin_pos,
        )


def make_transform(transform_type: str | TransformType) -> Transform:
    """Factory function to create transforms by type.

    Args:
        transform_type: Transform type string or enum

    Returns:
        Transform instance
    """
    if isinstance(transform_type, str):
        transform_type = TransformType(transform_type)

    if transform_type == TransformType.IDENTITY:
        return IdentityTransform()
    elif transform_type == TransformType.REFLECT_H:
        return ReflectHTransform()
    elif transform_type == TransformType.REFLECT_V:
        return ReflectVTransform()
    elif transform_type == TransformType.ROTATE_90:
        return RotateTransform(degrees=90)
    elif transform_type == TransformType.ROTATE_180:
        return RotateTransform(degrees=180)
    elif transform_type == TransformType.ROTATE_270:
        return RotateTransform(degrees=270)
    elif transform_type == TransformType.TRANSPOSE:
        return TransposeTransform()
    elif transform_type == TransformType.START_GOAL_SWAP:
        return StartGoalSwapTransform()
    else:
        raise ValueError(f"Unknown transform type: {transform_type}")


def get_all_transforms() -> list[Transform]:
    """Get all standard Telos transforms (excluding identity)."""
    return [
        ReflectHTransform(),
        ReflectVTransform(),
        RotateTransform(degrees=90),
        RotateTransform(degrees=180),
        RotateTransform(degrees=270),
        TransposeTransform(),
        StartGoalSwapTransform(),
    ]


def get_telos_transforms() -> list[Transform]:
    """Get the 4 transforms used in Telos paper evaluation.

    The paper uses: Reflect, Rotate, Transpose, StartGoalSwap
    We use horizontal reflect as the canonical reflect.
    """
    return [
        ReflectHTransform(),
        RotateTransform(degrees=90),
        TransposeTransform(),
        StartGoalSwapTransform(),
    ]


def apply_all_transforms(grid: "Grid", include_identity: bool = True) -> list[tuple[Transform, "Grid"]]:
    """Apply all transforms to a grid.

    Args:
        grid: Original grid
        include_identity: Whether to include the identity transform

    Returns:
        List of (transform, transformed_grid) pairs
    """
    results = []

    if include_identity:
        t = IdentityTransform()
        results.append((t, t.apply(grid)))

    for transform in get_telos_transforms():
        results.append((transform, transform.apply(grid)))

    return results


if __name__ == "__main__":
    from .gridgen import generate_grid

    print("Testing iso-difficulty transforms...")

    # Create a test grid
    grid = generate_grid(size=7, complexity=0.0, seed=42)
    print("Original grid:")
    print(grid.render())
    print(f"Agent: {grid.agent_pos}, Goal: {grid.goal_pos}")

    # Test each transform
    for transform in get_all_transforms():
        print(f"\n{transform.transform_type.value}:")
        transformed = transform.apply(grid)
        print(transformed.render())
        print(f"Agent: {transformed.agent_pos}, Goal: {transformed.goal_pos}")

        # Show action remapping
        print(f"Action remap: UP->{transform.remap_action('UP')}, "
              f"DOWN->{transform.remap_action('DOWN')}, "
              f"LEFT->{transform.remap_action('LEFT')}, "
              f"RIGHT->{transform.remap_action('RIGHT')}")
