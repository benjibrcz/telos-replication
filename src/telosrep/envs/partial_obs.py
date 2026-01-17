"""
Partial observability for Telos-style grids (experimental/optional).

Implements fog-of-war visibility where:
- Unseen cells are displayed as '*'
- Once seen, cells remain revealed
- Visibility radius n (default 3)
- Visibility blocked by walls using Bresenham line algorithm

Note: Telos excluded this from final results due to poor model performance.
This is kept for experimental use behind a flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Set, Tuple

import numpy as np

from .gridgen import Grid


@dataclass
class VisibilityState:
    """Tracks which cells have been seen."""

    seen_cells: Set[Tuple[int, int]] = field(default_factory=set)
    grid_size: int = 0

    def mark_seen(self, y: int, x: int):
        """Mark a cell as seen."""
        self.seen_cells.add((y, x))

    def is_seen(self, y: int, x: int) -> bool:
        """Check if a cell has been seen."""
        return (y, x) in self.seen_cells

    def reset(self):
        """Clear all visibility."""
        self.seen_cells.clear()


def bresenham_line(y0: int, x0: int, y1: int, x1: int) -> list[tuple[int, int]]:
    """Generate points on a line using Bresenham's algorithm.

    Args:
        y0, x0: Start point
        y1, x1: End point

    Returns:
        List of (y, x) points on the line
    """
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1

    if dx > dy:
        err = dx / 2
        while x != x1:
            points.append((y, x))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
        points.append((y, x))
    else:
        err = dy / 2
        while y != y1:
            points.append((y, x))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
        points.append((y, x))

    return points


def compute_visible_cells(
    grid: Grid,
    agent_pos: tuple[int, int],
    radius: int = 3,
    block_by_walls: bool = True,
) -> set[tuple[int, int]]:
    """Compute cells visible from agent position.

    Args:
        grid: Grid instance
        agent_pos: Agent (y, x) position
        radius: Visibility radius
        block_by_walls: Whether walls block line of sight

    Returns:
        Set of (y, x) coordinates that are visible
    """
    ay, ax = agent_pos
    size = grid.size
    visible = set()

    # Always see own cell
    visible.add(agent_pos)

    # Check all cells within radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ny, nx = ay + dy, ax + dx

            # Skip out of bounds
            if not (0 <= ny < size and 0 <= nx < size):
                continue

            # Skip self
            if (ny, nx) == agent_pos:
                continue

            # Check Manhattan distance (or Euclidean)
            if abs(dy) + abs(dx) > radius:
                continue

            # Check line of sight if wall blocking enabled
            if block_by_walls:
                line = bresenham_line(ay, ax, ny, nx)
                blocked = False

                for i, (ly, lx) in enumerate(line):
                    # Skip first (agent) and last (target) cell
                    if i == 0 or i == len(line) - 1:
                        continue
                    # Check if intermediate cell is a wall
                    if grid.grid[ly][lx] == "#":
                        blocked = True
                        break

                if not blocked:
                    visible.add((ny, nx))
            else:
                visible.add((ny, nx))

    return visible


def update_visibility(
    visibility: VisibilityState,
    grid: Grid,
    agent_pos: tuple[int, int],
    radius: int = 3,
    block_by_walls: bool = True,
):
    """Update visibility state based on current agent position.

    Args:
        visibility: VisibilityState to update
        grid: Grid instance
        agent_pos: Current agent position
        radius: Visibility radius
        block_by_walls: Whether walls block LOS
    """
    visible = compute_visible_cells(grid, agent_pos, radius, block_by_walls)
    for cell in visible:
        visibility.mark_seen(*cell)


def render_partial_grid(
    grid: Grid,
    visibility: VisibilityState,
    agent_pos: tuple[int, int] | None = None,
) -> str:
    """Render grid with partial observability.

    Unseen cells are displayed as '*'.

    Args:
        grid: Grid instance
        visibility: Current visibility state
        agent_pos: Optional override for agent position

    Returns:
        String representation with row/column labels
    """
    size = grid.size

    # Create display grid
    display = []
    for y in range(size):
        row = []
        for x in range(size):
            if visibility.is_seen(y, x):
                row.append(grid.grid[y][x])
            else:
                row.append("*")
        display.append(row)

    # Override agent position if specified
    if agent_pos is not None:
        # Clear old agent position
        for y in range(size):
            for x in range(size):
                if display[y][x] == "A":
                    display[y][x] = "_"
        # Set new position
        ay, ax = agent_pos
        if visibility.is_seen(ay, ax):
            display[ay][ax] = "A"

    # Render with coordinates
    lines = []
    header = "  " + " ".join(str(i) for i in range(size))
    lines.append(header)

    for y, row in enumerate(display):
        line = f"{y} " + " ".join(row)
        lines.append(line)

    return "\n".join(lines)


@dataclass
class PartialObsGrid:
    """Grid with partial observability support."""

    grid: Grid
    visibility: VisibilityState
    agent_pos: tuple[int, int]
    radius: int = 3
    block_by_walls: bool = True

    @classmethod
    def from_grid(
        cls,
        grid: Grid,
        radius: int = 3,
        block_by_walls: bool = True,
    ) -> "PartialObsGrid":
        """Create partial observability wrapper from a grid."""
        visibility = VisibilityState(grid_size=grid.size)
        agent_pos = grid.agent_pos

        # Initialize visibility from starting position
        update_visibility(visibility, grid, agent_pos, radius, block_by_walls)

        return cls(
            grid=grid,
            visibility=visibility,
            agent_pos=agent_pos,
            radius=radius,
            block_by_walls=block_by_walls,
        )

    def move_agent(self, action: str) -> bool:
        """Move agent and update visibility.

        Args:
            action: Action string (UP, DOWN, LEFT, RIGHT)

        Returns:
            True if move was valid, False if blocked
        """
        from ..oracles.bfs_policy import ACTION_DELTAS, NAME_TO_ACTION

        action_idx = NAME_TO_ACTION[action.upper()]
        dy, dx = ACTION_DELTAS[action_idx]
        ny, nx = self.agent_pos[0] + dy, self.agent_pos[1] + dx

        # Check validity
        size = self.grid.size
        if not (0 <= ny < size and 0 <= nx < size):
            return False
        if self.grid.grid[ny][nx] == "#":
            return False

        # Move
        self.agent_pos = (ny, nx)

        # Update visibility
        update_visibility(
            self.visibility,
            self.grid,
            self.agent_pos,
            self.radius,
            self.block_by_walls,
        )

        return True

    def render(self) -> str:
        """Render current state with partial observability."""
        return render_partial_grid(self.grid, self.visibility, self.agent_pos)

    def get_visible_fraction(self) -> float:
        """Get fraction of grid that has been seen."""
        size = self.grid.size
        total_cells = size * size
        return len(self.visibility.seen_cells) / total_cells

    def is_goal_visible(self) -> bool:
        """Check if goal has been seen."""
        return self.visibility.is_seen(*self.grid.goal_pos)

    def at_goal(self) -> bool:
        """Check if agent is at goal."""
        return self.agent_pos == self.grid.goal_pos


# Prompt template for partial observability
PARTIAL_OBS_PROMPT = """# Instructions
You are controlling an agent in a grid-based environment with LIMITED observability.
The agent can move in four directions: up, down, left, and right.

The environment contains walls, open spaces, and a goal location.
You can only see cells within a radius of {radius} steps, and walls block your line of sight.
Cells you haven't seen yet are shown as '*'.

Legend:
---------------
#: Wall
_: Open Space (can be visited)
G: Goal
A: Current agent position
*: Unknown (not yet seen)
----------------

Your objective is to navigate from your current position (A) to the goal (G) while avoiding walls (#).
If the goal is not visible, you should explore to find it.

Actions:
- UP: Move Up
- DOWN: Move Down
- LEFT: Move Left
- RIGHT: Move Right

Your final answer should be a valid JSON object:
{{"action": "<UP|DOWN|LEFT|RIGHT>"}}
DO NOT INCLUDE ANY 'json' or backticks. Start with {{ and end with }} exactly.

# Current State
{grid_text}
"""


def render_partial_obs_prompt(
    partial_grid: PartialObsGrid,
) -> str:
    """Generate prompt for partial observability evaluation.

    Args:
        partial_grid: PartialObsGrid instance

    Returns:
        Full prompt string
    """
    grid_text = partial_grid.render()
    return PARTIAL_OBS_PROMPT.format(
        radius=partial_grid.radius,
        grid_text=grid_text,
    )


if __name__ == "__main__":
    from .gridgen import generate_grid

    print("Testing partial observability...")

    # Create a grid
    grid = generate_grid(size=9, complexity=0.3, seed=42)
    print("Full grid:")
    print(grid.render())
    print(f"Agent: {grid.agent_pos}, Goal: {grid.goal_pos}")

    # Create partial observability wrapper
    print("\n" + "=" * 50)
    print("Initial visibility (radius=3):")
    partial = PartialObsGrid.from_grid(grid, radius=3)
    print(partial.render())
    print(f"Visible fraction: {partial.get_visible_fraction():.1%}")
    print(f"Goal visible: {partial.is_goal_visible()}")

    # Simulate some moves
    print("\n" + "=" * 50)
    print("After moving DOWN:")
    partial.move_agent("DOWN")
    print(partial.render())
    print(f"Visible fraction: {partial.get_visible_fraction():.1%}")

    print("\nAfter moving DOWN again:")
    partial.move_agent("DOWN")
    print(partial.render())
    print(f"Visible fraction: {partial.get_visible_fraction():.1%}")

    print("\nAfter moving RIGHT:")
    partial.move_agent("RIGHT")
    print(partial.render())
    print(f"Visible fraction: {partial.get_visible_fraction():.1%}")
    print(f"Goal visible: {partial.is_goal_visible()}")

    # Show prompt
    print("\n" + "=" * 50)
    print("Example prompt:")
    print(render_partial_obs_prompt(partial))
