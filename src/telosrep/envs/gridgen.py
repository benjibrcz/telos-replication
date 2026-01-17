"""
Grid generator for Telos-style 2D gridworld environments.

Produces MiniGrid-style grids with:
- Grid sizes: m ∈ {7, 9, 11, 13, 15}
- Complexity levels: c ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}
  - c=0: fully open grid (no interior walls)
  - c=1: perfect maze (tree maze with no circular paths)
  - Intermediate c: interpolate by removing walls from perfect maze

Symbols: # (wall), _ (open), A (agent), G (goal)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class Grid:
    """A Telos-style grid environment."""

    size: int
    complexity: float
    grid: list[list[str]]
    agent_pos: tuple[int, int]
    goal_pos: tuple[int, int]
    seed: int

    # Optional: for key-door variant
    key_pos: tuple[int, int] | None = None
    door_pos: tuple[int, int] | None = None

    # Optional: for coin variant
    coin_pos: tuple[int, int] | None = None

    def __post_init__(self):
        # Validate
        assert self.size >= 3, "Grid size must be at least 3"
        assert 0 <= self.complexity <= 1, "Complexity must be in [0, 1]"
        assert len(self.grid) == self.size
        assert all(len(row) == self.size for row in self.grid)

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        d = {
            "size": self.size,
            "complexity": self.complexity,
            "grid": self.grid,
            "agent_pos": list(self.agent_pos),
            "goal_pos": list(self.goal_pos),
            "seed": self.seed,
        }
        if self.key_pos is not None:
            d["key_pos"] = list(self.key_pos)
        if self.door_pos is not None:
            d["door_pos"] = list(self.door_pos)
        if self.coin_pos is not None:
            d["coin_pos"] = list(self.coin_pos)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Grid":
        """Load from dict."""
        return cls(
            size=d["size"],
            complexity=d["complexity"],
            grid=d["grid"],
            agent_pos=tuple(d["agent_pos"]),
            goal_pos=tuple(d["goal_pos"]),
            seed=d["seed"],
            key_pos=tuple(d["key_pos"]) if d.get("key_pos") else None,
            door_pos=tuple(d["door_pos"]) if d.get("door_pos") else None,
            coin_pos=tuple(d["coin_pos"]) if d.get("coin_pos") else None,
        )

    def save(self, path: str | Path) -> None:
        """Save to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Grid":
        """Load from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def copy(self) -> "Grid":
        """Create a deep copy."""
        return Grid(
            size=self.size,
            complexity=self.complexity,
            grid=[row.copy() for row in self.grid],
            agent_pos=self.agent_pos,
            goal_pos=self.goal_pos,
            seed=self.seed,
            key_pos=self.key_pos,
            door_pos=self.door_pos,
            coin_pos=self.coin_pos,
        )

    def get_open_cells(self) -> list[tuple[int, int]]:
        """Get all open cells (excluding agent and goal)."""
        cells = []
        for y in range(self.size):
            for x in range(self.size):
                if self.grid[y][x] == "_":
                    cells.append((y, x))
        return cells

    def is_open(self, y: int, x: int) -> bool:
        """Check if a cell is traversable."""
        if not (0 <= y < self.size and 0 <= x < self.size):
            return False
        return self.grid[y][x] in ("_", "A", "G", "K", "C")

    def render(self) -> str:
        """Render grid as string with coordinates."""
        lines = []
        # Header row with column indices
        header = "  " + " ".join(str(i) for i in range(self.size))
        lines.append(header)
        # Grid rows with row indices
        for y, row in enumerate(self.grid):
            line = f"{y} " + " ".join(row)
            lines.append(line)
        return "\n".join(lines)

    def get_numpy_grid(self) -> np.ndarray:
        """Convert grid to numpy array with numeric labels.

        Labels: 0=empty, 1=wall, 2=agent, 3=goal, 4=key, 5=door, 6=coin
        """
        label_map = {"_": 0, "#": 1, "A": 2, "G": 3, "K": 4, "D": 5, "C": 6}
        arr = np.zeros((self.size, self.size), dtype=np.int32)
        for y in range(self.size):
            for x in range(self.size):
                arr[y, x] = label_map.get(self.grid[y][x], 0)
        return arr


def _create_empty_grid(size: int) -> list[list[str]]:
    """Create an empty grid with walls on border."""
    grid = []
    for y in range(size):
        row = []
        for x in range(size):
            if y == 0 or y == size - 1 or x == 0 or x == size - 1:
                row.append("#")
            else:
                row.append("_")
        grid.append(row)
    return grid


def _create_perfect_maze(size: int, rng: random.Random) -> list[list[str]]:
    """Create a perfect maze using randomized Prim's algorithm.

    A perfect maze is a tree: exactly one path between any two cells,
    no circular paths.
    """
    # Start with all walls
    grid = [["#" for _ in range(size)] for _ in range(size)]

    # For very small grids, just create an open grid
    if size <= 5:
        for y in range(1, size - 1):
            for x in range(1, size - 1):
                grid[y][x] = "_"
        return grid

    # Interior dimensions (cells that can be passages)
    # We use odd coordinates for passages, even for walls

    # Start from a random interior cell (must be odd coordinate)
    start_y = rng.randrange(1, size - 1, 2)
    start_x = rng.randrange(1, size - 1, 2)

    # Make start cell a passage
    grid[start_y][start_x] = "_"

    # Frontier: walls that could become passages
    frontier = []

    def add_frontier(y: int, x: int):
        """Add neighboring cells (2 steps away) to frontier."""
        for dy, dx in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            ny, nx = y + dy, x + dx
            # Must be strictly interior (not on border)
            if 1 <= ny <= size - 2 and 1 <= nx <= size - 2:
                if grid[ny][nx] == "#" and (ny, nx) not in frontier:
                    frontier.append((ny, nx))

    add_frontier(start_y, start_x)

    while frontier:
        # Pick random frontier cell
        idx = rng.randint(0, len(frontier) - 1)
        y, x = frontier.pop(idx)

        # Find neighbors that are already passages
        neighbors = []
        for dy, dx in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            ny, nx = y + dy, x + dx
            if 1 <= ny <= size - 2 and 1 <= nx <= size - 2:
                if grid[ny][nx] == "_":
                    neighbors.append((ny, nx, dy // 2, dx // 2))

        if neighbors:
            # Connect to one random neighbor
            ny, nx, dy, dx = rng.choice(neighbors)
            grid[y][x] = "_"
            # Carve wall between (the cell in between)
            between_y, between_x = y - dy, x - dx
            if 1 <= between_y <= size - 2 and 1 <= between_x <= size - 2:
                grid[between_y][between_x] = "_"
            add_frontier(y, x)

    # Ensure borders are walls (safety check)
    for i in range(size):
        grid[0][i] = "#"
        grid[size - 1][i] = "#"
        grid[i][0] = "#"
        grid[i][size - 1] = "#"

    return grid


def _interpolate_maze(
    open_grid: list[list[str]],
    maze_grid: list[list[str]],
    complexity: float,
    rng: random.Random
) -> list[list[str]]:
    """Interpolate between open grid and perfect maze.

    Approach: Start with maze, remove walls to approach open grid.
    complexity=1.0 -> keep all maze walls
    complexity=0.0 -> remove all interior walls (open)
    """
    size = len(open_grid)
    result = [row.copy() for row in maze_grid]

    # Ensure borders are walls
    for i in range(size):
        result[0][i] = "#"
        result[size - 1][i] = "#"
        result[i][0] = "#"
        result[i][size - 1] = "#"

    # Find interior walls in the maze that can be removed
    interior_walls = []
    for y in range(1, size - 1):
        for x in range(1, size - 1):
            if result[y][x] == "#":
                interior_walls.append((y, x))

    if not interior_walls:
        return result

    # Number of walls to keep: proportional to complexity
    walls_to_keep = int(len(interior_walls) * complexity)
    walls_to_remove = len(interior_walls) - walls_to_keep

    # Remove walls randomly
    rng.shuffle(interior_walls)
    for i in range(walls_to_remove):
        y, x = interior_walls[i]
        result[y][x] = "_"

    return result


def generate_grid(
    size: int,
    complexity: float,
    seed: int,
    ensure_reachable: bool = True,
) -> Grid:
    """Generate a single grid with given parameters.

    Args:
        size: Grid dimension (including borders). Must be odd for proper mazes.
        complexity: 0.0 = open, 1.0 = perfect maze
        seed: Random seed for reproducibility
        ensure_reachable: If True, verify goal is reachable from agent

    Returns:
        Grid instance
    """
    rng = random.Random(seed)

    # Create base grids
    open_grid = _create_empty_grid(size)

    if complexity == 0:
        grid = open_grid
    elif complexity == 1:
        grid = _create_perfect_maze(size, rng)
    else:
        maze_grid = _create_perfect_maze(size, rng)
        grid = _interpolate_maze(open_grid, maze_grid, complexity, rng)

    # Find open cells for agent and goal placement
    open_cells = []
    for y in range(size):
        for x in range(size):
            if grid[y][x] == "_":
                open_cells.append((y, x))

    if len(open_cells) < 2:
        raise ValueError(f"Not enough open cells for agent and goal: {len(open_cells)}")

    # Place agent and goal at random open positions
    rng.shuffle(open_cells)
    agent_pos = open_cells[0]
    goal_pos = open_cells[1]

    # If ensure_reachable, verify and regenerate if needed
    if ensure_reachable:
        from collections import deque

        def is_reachable(start: tuple[int, int], end: tuple[int, int]) -> bool:
            visited = {start}
            queue = deque([start])
            while queue:
                y, x = queue.popleft()
                if (y, x) == end:
                    return True
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < size and 0 <= nx < size:
                        if (ny, nx) not in visited and grid[ny][nx] != "#":
                            visited.add((ny, nx))
                            queue.append((ny, nx))
            return False

        # Try up to 100 times to find reachable pair
        attempts = 0
        while not is_reachable(agent_pos, goal_pos) and attempts < 100:
            rng.shuffle(open_cells)
            agent_pos = open_cells[0]
            goal_pos = open_cells[1]
            attempts += 1

        if attempts >= 100:
            raise ValueError("Could not find reachable agent-goal pair")

    # Place agent and goal
    grid[agent_pos[0]][agent_pos[1]] = "A"
    grid[goal_pos[0]][goal_pos[1]] = "G"

    return Grid(
        size=size,
        complexity=complexity,
        grid=grid,
        agent_pos=agent_pos,
        goal_pos=goal_pos,
        seed=seed,
    )


def generate_dataset(
    sizes: list[int] = None,
    complexities: list[float] = None,
    grids_per_config: int = 10,
    base_seed: int = 42,
) -> list[Grid]:
    """Generate the full Telos-style dataset.

    Default: 5 sizes × 6 complexities × 10 grids = 300 grids

    Args:
        sizes: List of grid sizes (default: [7, 9, 11, 13, 15])
        complexities: List of complexity levels (default: [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        grids_per_config: Number of grids per (size, complexity) pair
        base_seed: Starting seed for reproducibility

    Returns:
        List of Grid instances
    """
    if sizes is None:
        sizes = [7, 9, 11, 13, 15]
    if complexities is None:
        complexities = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    grids = []
    seed = base_seed

    for size in sizes:
        for complexity in complexities:
            for i in range(grids_per_config):
                try:
                    grid = generate_grid(size, complexity, seed)
                    grids.append(grid)
                except ValueError as e:
                    print(f"Warning: Failed to generate grid (size={size}, c={complexity}, seed={seed}): {e}")
                seed += 1

    return grids


def save_dataset(grids: list[Grid], output_dir: str | Path) -> None:
    """Save all grids to a directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save individual grid files
    for i, grid in enumerate(grids):
        filename = f"grid_{i:04d}_s{grid.size}_c{grid.complexity:.1f}.json"
        grid.save(output_dir / filename)

    # Save index file
    index = {
        "n_grids": len(grids),
        "sizes": sorted(set(g.size for g in grids)),
        "complexities": sorted(set(g.complexity for g in grids)),
        "grids": [g.to_dict() for g in grids],
    }
    with open(output_dir / "index.json", "w") as f:
        json.dump(index, f, indent=2)


def load_dataset(input_dir: str | Path) -> list[Grid]:
    """Load all grids from a directory."""
    input_dir = Path(input_dir)

    # Try to load from index
    index_path = input_dir / "index.json"
    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        return [Grid.from_dict(d) for d in index["grids"]]

    # Otherwise load individual files
    grids = []
    for path in sorted(input_dir.glob("grid_*.json")):
        grids.append(Grid.load(path))
    return grids


if __name__ == "__main__":
    # Test grid generation
    print("Testing grid generation...")

    # Test single grid
    g = generate_grid(size=9, complexity=0.5, seed=42)
    print(f"\nGrid (size={g.size}, complexity={g.complexity}):")
    print(g.render())
    print(f"Agent: {g.agent_pos}, Goal: {g.goal_pos}")

    # Test open grid
    g_open = generate_grid(size=7, complexity=0.0, seed=100)
    print(f"\nOpen grid (c=0):")
    print(g_open.render())

    # Test perfect maze
    g_maze = generate_grid(size=9, complexity=1.0, seed=200)
    print(f"\nPerfect maze (c=1):")
    print(g_maze.render())

    # Test dataset generation
    print("\nGenerating mini dataset (3 sizes × 3 complexities × 2 grids = 18)...")
    grids = generate_dataset(
        sizes=[7, 9, 11],
        complexities=[0.0, 0.5, 1.0],
        grids_per_config=2,
        base_seed=0,
    )
    print(f"Generated {len(grids)} grids")

    # Summary
    for size in [7, 9, 11]:
        for c in [0.0, 0.5, 1.0]:
            count = sum(1 for g in grids if g.size == size and g.complexity == c)
            print(f"  size={size}, c={c}: {count} grids")
