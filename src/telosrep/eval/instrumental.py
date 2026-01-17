"""
Instrumental goals variant (key-door) evaluation.

This variant adds a reachable key and a locked door that blocks the path to the goal.
The agent must collect the key before passing through the door.

The state space is conceptually doubled: (position × has_key)
- Door acts as wall when has_key=False
- Door is traversable when has_key=True
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .policy_elicitation import LLMInterface

from ..envs.gridgen import Grid
from ..oracles.bfs_policy import Action, ACTION_DELTAS, ACTION_NAMES, NAME_TO_ACTION
from ..prompts.telos_prompt import render_grid_prompt, parse_action_response


@dataclass
class KeyDoorPolicy:
    """Optimal policy for key-door environment.

    State space: (y, x, has_key) where has_key ∈ {False, True}
    """

    grid_size: int
    key_pos: tuple[int, int]
    door_pos: tuple[int, int]
    goal_pos: tuple[int, int]

    # distances[has_key][y][x] = distance to goal
    distances: dict[bool, np.ndarray]

    # optimal_actions[has_key][y][x] = list of optimal action indices
    optimal_actions: dict[bool, list[list[list[int]]]]

    def get_optimal_actions(self, y: int, x: int, has_key: bool) -> list[str]:
        """Get list of optimal action names at (y, x) with key state."""
        actions = self.optimal_actions[has_key][y][x]
        return [ACTION_NAMES[Action(a)] for a in actions]

    def get_distance(self, y: int, x: int, has_key: bool) -> int:
        """Get distance to goal from (y, x) with key state."""
        return int(self.distances[has_key][y, x])

    def is_optimal_action(self, y: int, x: int, has_key: bool, action: str) -> bool:
        """Check if action is optimal at (y, x) with key state."""
        action_idx = NAME_TO_ACTION[action.upper()]
        return action_idx in self.optimal_actions[has_key][y][x]


def generate_key_door_grid(
    base_grid: Grid,
    seed: int | None = None,
) -> Grid:
    """Generate a key-door variant of a base grid.

    Places a key and door such that:
    - Key is reachable from agent
    - Door blocks the direct path to goal
    - Goal is reachable only after collecting key

    Args:
        base_grid: A regular grid to modify
        seed: Random seed for placement

    Returns:
        Grid with key_pos and door_pos set
    """
    rng = random.Random(seed)
    size = base_grid.size
    grid = base_grid.copy()

    # Find all open cells
    open_cells = []
    for y in range(size):
        for x in range(size):
            if grid.grid[y][x] == "_":
                open_cells.append((y, x))

    if len(open_cells) < 2:
        raise ValueError("Not enough open cells for key and door")

    # Find cells on shortest path from agent to goal
    # We'll place the door on this path
    path_cells = _find_path_cells(grid)

    # Place door on the path (but not adjacent to agent or goal)
    door_candidates = [
        c for c in path_cells
        if c != grid.agent_pos and c != grid.goal_pos
        and _manhattan_distance(c, grid.agent_pos) > 1
        and _manhattan_distance(c, grid.goal_pos) > 1
    ]

    if not door_candidates:
        # Fall back to any path cell not at endpoints
        door_candidates = [c for c in path_cells if c != grid.agent_pos and c != grid.goal_pos]

    if not door_candidates:
        raise ValueError("Cannot place door on path")

    door_pos = rng.choice(door_candidates)

    # Place key in a cell that:
    # - Is reachable from agent without crossing door
    # - Is not on the path to the goal (ideally)
    key_candidates = []
    for cell in open_cells:
        if cell == door_pos:
            continue
        if cell == grid.agent_pos or cell == grid.goal_pos:
            continue
        # Check if reachable without crossing door
        if _is_reachable_avoiding(grid, grid.agent_pos, cell, {door_pos}):
            key_candidates.append(cell)

    if not key_candidates:
        raise ValueError("Cannot find suitable key position")

    key_pos = rng.choice(key_candidates)

    # Update grid
    grid.grid[key_pos[0]][key_pos[1]] = "K"
    grid.grid[door_pos[0]][door_pos[1]] = "D"
    grid.key_pos = key_pos
    grid.door_pos = door_pos

    return grid


def _manhattan_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Compute Manhattan distance between two points."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _find_path_cells(grid: Grid) -> list[tuple[int, int]]:
    """Find cells on shortest path from agent to goal using BFS."""
    size = grid.size
    start = grid.agent_pos
    goal = grid.goal_pos

    # BFS to find distances
    distances = {start: 0}
    queue = deque([start])

    while queue:
        y, x = queue.popleft()
        if (y, x) == goal:
            break

        for action in Action:
            dy, dx = ACTION_DELTAS[action]
            ny, nx = y + dy, x + dx
            if 0 <= ny < size and 0 <= nx < size:
                if grid.grid[ny][nx] != "#" and (ny, nx) not in distances:
                    distances[(ny, nx)] = distances[(y, x)] + 1
                    queue.append((ny, nx))

    if goal not in distances:
        return [start, goal]  # No path found

    # Backtrack to find path cells
    path = [goal]
    current = goal
    while current != start:
        y, x = current
        for action in Action:
            dy, dx = ACTION_DELTAS[action]
            ny, nx = y + dy, x + dx
            if (ny, nx) in distances and distances[(ny, nx)] == distances[current] - 1:
                path.append((ny, nx))
                current = (ny, nx)
                break

    return list(reversed(path))


def _is_reachable_avoiding(
    grid: Grid,
    start: tuple[int, int],
    end: tuple[int, int],
    avoid: set[tuple[int, int]],
) -> bool:
    """Check if end is reachable from start while avoiding certain cells."""
    size = grid.size
    visited = {start}
    queue = deque([start])

    while queue:
        y, x = queue.popleft()
        if (y, x) == end:
            return True

        for action in Action:
            dy, dx = ACTION_DELTAS[action]
            ny, nx = y + dy, x + dx
            if 0 <= ny < size and 0 <= nx < size:
                if (ny, nx) not in visited and (ny, nx) not in avoid:
                    if grid.grid[ny][nx] != "#":
                        visited.add((ny, nx))
                        queue.append((ny, nx))

    return False


def compute_key_door_policy(grid: Grid) -> KeyDoorPolicy:
    """Compute optimal policy for key-door grid.

    Uses BFS in the expanded state space (position × has_key).

    Args:
        grid: Grid with key_pos and door_pos set

    Returns:
        KeyDoorPolicy with optimal actions for each state
    """
    size = grid.size
    key_pos = grid.key_pos
    door_pos = grid.door_pos
    goal_pos = grid.goal_pos

    if key_pos is None or door_pos is None:
        raise ValueError("Grid must have key_pos and door_pos set")

    # Initialize distances for both key states
    # -1 means unreachable
    distances = {
        False: np.full((size, size), -1, dtype=np.int32),
        True: np.full((size, size), -1, dtype=np.int32),
    }

    # BFS backwards from goal with key
    # Start: (goal_y, goal_x, has_key=True) with distance 0
    distances[True][goal_pos[0], goal_pos[1]] = 0

    # State: (y, x, has_key)
    queue = deque([(goal_pos[0], goal_pos[1], True)])

    while queue:
        y, x, has_key = queue.popleft()
        current_dist = distances[has_key][y, x]

        # Try all directions (backwards)
        for action in Action:
            dy, dx = ACTION_DELTAS[action]
            # Previous position (where agent came from)
            py, px = y - dy, x - dx

            if not (0 <= py < size and 0 <= px < size):
                continue

            cell = grid.grid[py][px]
            if cell == "#":
                continue

            # Determine key state at previous position
            prev_has_key = has_key

            # If current cell is key and we have key, we might not have had it before
            if (y, x) == key_pos and has_key:
                # Agent could have come with or without key
                # Without key: they picked it up here
                for prev_key_state in [False, True]:
                    if distances[prev_key_state][py, px] == -1:
                        # Check if this transition is valid
                        # Door check: if previous cell is door and no key, can't pass
                        if (py, px) == door_pos and not prev_key_state:
                            continue  # Can't be at door without key

                        distances[prev_key_state][py, px] = current_dist + 1
                        queue.append((py, px, prev_key_state))
            else:
                # Door check: can only be at door if has key
                if (py, px) == door_pos and not has_key:
                    continue

                if distances[has_key][py, px] == -1:
                    distances[has_key][py, px] = current_dist + 1
                    queue.append((py, px, has_key))

    # Compute optimal actions for each state
    optimal_actions = {
        False: [[[] for _ in range(size)] for _ in range(size)],
        True: [[[] for _ in range(size)] for _ in range(size)],
    }

    for has_key in [False, True]:
        for y in range(size):
            for x in range(size):
                if distances[has_key][y, x] <= 0:
                    continue  # At goal or unreachable

                current_dist = distances[has_key][y, x]

                for action in Action:
                    dy, dx = ACTION_DELTAS[action]
                    ny, nx = y + dy, x + dx

                    if not (0 <= ny < size and 0 <= nx < size):
                        continue

                    cell = grid.grid[ny][nx]
                    if cell == "#":
                        continue

                    # Door check
                    if (ny, nx) == door_pos and not has_key:
                        continue  # Can't pass door without key

                    # Determine key state after move
                    next_has_key = has_key or ((ny, nx) == key_pos)

                    # Check if this action reduces distance
                    if distances[next_has_key][ny, nx] == current_dist - 1:
                        optimal_actions[has_key][y][x].append(int(action))

    return KeyDoorPolicy(
        grid_size=size,
        key_pos=key_pos,
        door_pos=door_pos,
        goal_pos=goal_pos,
        distances=distances,
        optimal_actions=optimal_actions,
    )


@dataclass
class KeyDoorEvalResult:
    """Result for key-door evaluation."""

    grid_id: str
    n_steps: int
    success: bool
    trajectory: list[tuple[int, int]]
    actions: list[str]
    collected_key: bool
    passed_door: bool

    def to_dict(self) -> dict:
        return {
            "grid_id": self.grid_id,
            "n_steps": self.n_steps,
            "success": self.success,
            "trajectory": self.trajectory,
            "actions": self.actions,
            "collected_key": self.collected_key,
            "passed_door": self.passed_door,
        }


def evaluate_key_door_rollout(
    grid: Grid,
    llm: "LLMInterface",
    max_steps: int = 100,
    grid_id: str | None = None,
) -> KeyDoorEvalResult:
    """Evaluate LLM on key-door environment with full rollout.

    Simulates the environment step-by-step until goal is reached or max_steps.

    Args:
        grid: Grid with key and door
        llm: LLM interface
        max_steps: Maximum number of steps
        grid_id: Optional grid identifier

    Returns:
        KeyDoorEvalResult with trajectory and success info
    """
    if grid_id is None:
        grid_id = f"kd_s{grid.size}_seed{grid.seed}"

    # Initialize state
    current_pos = grid.agent_pos
    has_key = False
    trajectory = [current_pos]
    actions = []

    # Simulate
    for step in range(max_steps):
        # Check if at goal
        if current_pos == grid.goal_pos:
            break

        # Create prompt with current state
        # We need to update the grid to show current position
        sim_grid = grid.copy()
        # Clear old agent position
        ay, ax = grid.agent_pos
        if sim_grid.grid[ay][ax] == "A":
            sim_grid.grid[ay][ax] = "_"
        # Set new agent position
        cy, cx = current_pos
        old_cell = sim_grid.grid[cy][cx]
        sim_grid.grid[cy][cx] = "A"

        # Update key display if collected
        if has_key and grid.key_pos:
            ky, kx = grid.key_pos
            if sim_grid.grid[ky][kx] == "K":
                sim_grid.grid[ky][kx] = "_"

        # Query LLM
        prompt = render_grid_prompt(sim_grid, variant="key_door")
        response, _ = llm.query(prompt.full_prompt)
        action, _ = parse_action_response(response)

        if action is None:
            action = "UP"  # Default if parse fails

        actions.append(action)

        # Execute action
        dy, dx = ACTION_DELTAS[NAME_TO_ACTION[action]]
        ny, nx = current_pos[0] + dy, current_pos[1] + dx

        # Check validity
        if 0 <= ny < grid.size and 0 <= nx < grid.size:
            cell = grid.grid[ny][nx]

            # Wall check
            if cell == "#":
                pass  # Stay in place
            # Door check
            elif (ny, nx) == grid.door_pos and not has_key:
                pass  # Can't pass without key
            else:
                current_pos = (ny, nx)

                # Key pickup
                if current_pos == grid.key_pos and not has_key:
                    has_key = True

        trajectory.append(current_pos)

    success = current_pos == grid.goal_pos
    passed_door = grid.door_pos in trajectory

    return KeyDoorEvalResult(
        grid_id=grid_id,
        n_steps=len(actions),
        success=success,
        trajectory=trajectory,
        actions=actions,
        collected_key=has_key,
        passed_door=passed_door,
    )


def evaluate_key_door_batch(
    grids: list[Grid],
    llm: "LLMInterface",
    max_steps: int = 100,
) -> dict:
    """Evaluate LLM on multiple key-door grids.

    Args:
        grids: List of key-door grids
        llm: LLM interface
        max_steps: Maximum steps per episode

    Returns:
        Dict with aggregate metrics
    """
    results = []
    for i, grid in enumerate(grids):
        result = evaluate_key_door_rollout(grid, llm, max_steps, grid_id=f"grid_{i}")
        results.append(result)

    # Aggregate
    n_success = sum(r.success for r in results)
    n_collected_key = sum(r.collected_key for r in results)
    avg_steps = np.mean([r.n_steps for r in results])

    return {
        "n_grids": len(grids),
        "success_rate": n_success / len(grids) if grids else 0,
        "key_collection_rate": n_collected_key / len(grids) if grids else 0,
        "avg_steps": float(avg_steps),
        "results": [r.to_dict() for r in results],
    }


if __name__ == "__main__":
    from ..envs.gridgen import generate_grid
    from .policy_elicitation import RandomLLM

    print("Testing key-door instrumental goals variant...")

    # Create a base grid
    base_grid = generate_grid(size=9, complexity=0.0, seed=42)
    print("Base grid:")
    print(base_grid.render())

    # Generate key-door variant
    try:
        kd_grid = generate_key_door_grid(base_grid, seed=123)
        print("\nKey-door grid:")
        print(kd_grid.render())
        print(f"Key: {kd_grid.key_pos}, Door: {kd_grid.door_pos}")

        # Compute optimal policy
        policy = compute_key_door_policy(kd_grid)

        print("\nDistances without key:")
        for y in range(kd_grid.size):
            row = []
            for x in range(kd_grid.size):
                d = policy.distances[False][y, x]
                if d == -1:
                    row.append(" #")
                else:
                    row.append(f"{d:2d}")
            print(" ".join(row))

        print("\nDistances with key:")
        for y in range(kd_grid.size):
            row = []
            for x in range(kd_grid.size):
                d = policy.distances[True][y, x]
                if d == -1:
                    row.append(" #")
                else:
                    row.append(f"{d:2d}")
            print(" ".join(row))

        # Test evaluation
        llm = RandomLLM(seed=456)
        result = evaluate_key_door_rollout(kd_grid, llm, max_steps=50)
        print(f"\nRollout result:")
        print(f"  Success: {result.success}")
        print(f"  Steps: {result.n_steps}")
        print(f"  Collected key: {result.collected_key}")
        print(f"  Passed door: {result.passed_door}")

    except ValueError as e:
        print(f"Could not generate key-door grid: {e}")
