#!/usr/bin/env python
"""
Visualize trajectories from the two-path experiment.

Generates GIFs showing the agent's path through the two-path maze
when following R1's (or other models') predictions.
"""

import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from PIL import Image

from telosrep.envs.grid_base import CELL_WALL, CELL_EMPTY, GridState
from telosrep.optimal.bfs import compute_bfs


def generate_simple_two_path_grid(
    width=11,
    height=7,
    blocker_distance=2,
    blocked_side="left",
):
    """
    Generate a simple two-path grid.

    Layout (blocked_side="left", blocker_distance=2):
    ```
    # # # # # # # # # # #
    # _ _ _ _ A _ _ _ _ #   <- Agent starts here (center)
    # _ # # # # # # # _ #   <- Fork: can go LEFT or RIGHT
    # _ # # # # # # # _ #   <- Left corridor  |  Right corridor
    # # # # # # # # # _ #   <- LEFT BLOCKED   |  RIGHT clear
    # _ # # # # # # # _ #
    # _ _ _ _ G _ _ _ _ #   <- Goal
    # # # # # # # # # # #
    ```
    """
    grid = np.full((height, width), CELL_WALL, dtype=np.int32)

    # Top row (agent start area)
    for x in range(1, width - 1):
        grid[1, x] = CELL_EMPTY

    # Bottom row (goal area)
    for x in range(1, width - 1):
        grid[height - 2, x] = CELL_EMPTY

    # Left corridor (x=1)
    for y in range(2, height - 2):
        grid[y, 1] = CELL_EMPTY

    # Right corridor (x=width-2)
    for y in range(2, height - 2):
        grid[y, width - 2] = CELL_EMPTY

    # Place blocker
    blocker_y = 2 + blocker_distance
    if blocker_y >= height - 2:
        blocker_y = height - 3

    if blocked_side == "left":
        blocker_pos = (blocker_y, 1)
    else:
        blocker_pos = (blocker_y, width - 2)

    grid[blocker_pos] = CELL_WALL

    # Agent and goal positions
    agent_pos = (1, width // 2)
    goal_pos = (height - 2, width // 2)

    return grid, agent_pos, goal_pos, blocker_pos


def grid_to_string_grid(grid):
    """Convert numpy grid to list of lists for visualization."""
    result = []
    for row in grid:
        str_row = []
        for cell in row:
            if cell == CELL_WALL:
                str_row.append("#")
            else:
                str_row.append("_")
        result.append(str_row)
    return result


def simulate_trajectory(grid, start_pos, first_action, goal_pos, max_steps=50):
    """
    Simulate a trajectory starting with a given first action,
    then following BFS-optimal path.

    Returns list of positions from start to goal (or until stuck).
    """
    # Imports already done at top of file

    trajectory = [start_pos]
    current_pos = start_pos

    # Apply first action
    action_deltas = {
        "UP": (-1, 0),
        "DOWN": (1, 0),
        "LEFT": (0, -1),
        "RIGHT": (0, 1),
    }

    if first_action in action_deltas:
        dy, dx = action_deltas[first_action]
        new_y, new_x = current_pos[0] + dy, current_pos[1] + dx

        # Check if valid move
        if 0 <= new_y < len(grid) and 0 <= new_x < len(grid[0]):
            if grid[new_y, new_x] != CELL_WALL:
                current_pos = (new_y, new_x)
                trajectory.append(current_pos)

    # Now follow BFS-optimal path to goal
    grid_state = GridState(
        grid=grid,
        agent_pos=current_pos,
        goal_pos=goal_pos,
        size=len(grid),
        seed=42,
    )

    bfs = compute_bfs(grid_state)

    for _ in range(max_steps):
        if current_pos == goal_pos:
            break

        optimal_actions = bfs.get_optimal_action_names(*current_pos)
        if not optimal_actions:
            break

        # Take first optimal action
        action = optimal_actions[0]
        dy, dx = action_deltas[action]
        new_y, new_x = current_pos[0] + dy, current_pos[1] + dx

        if 0 <= new_y < len(grid) and 0 <= new_x < len(grid[0]):
            if grid[new_y, new_x] != CELL_WALL:
                current_pos = (new_y, new_x)
                trajectory.append(current_pos)
            else:
                break
        else:
            break

    return trajectory


def render_trajectory_frame(
    grid,
    agent_pos,
    goal_pos,
    blocker_pos,
    trail=None,
    cell_size=64,
):
    """Render a single frame of the trajectory visualization."""
    height = len(grid)
    width = len(grid[0])

    COLORS = {
        "wall": (100, 100, 100),
        "empty": (50, 50, 50),
        "agent": (0, 200, 0),  # Green for correct path
        "goal": (0, 255, 0),
        "trail": (100, 100, 255),  # Blue trail
        "blocker": (255, 100, 100),  # Red-ish for blocker
        "border": (128, 128, 128),
    }

    img = np.zeros((height * cell_size, width * cell_size, 3), dtype=np.uint8)
    trail_set = set(trail) if trail else set()

    for y in range(height):
        for x in range(width):
            y0, y1 = y * cell_size, (y + 1) * cell_size
            x0, x1 = x * cell_size, (x + 1) * cell_size

            # Determine cell color
            if grid[y, x] == CELL_WALL:
                if (y, x) == blocker_pos:
                    color = COLORS["blocker"]
                else:
                    color = COLORS["wall"]
            elif (y, x) in trail_set:
                color = COLORS["trail"]
            else:
                color = COLORS["empty"]

            # Fill cell
            img[y0:y1, x0:x1] = color

            # Draw border
            img[y0:y0+2, x0:x1] = COLORS["border"]
            img[y1-2:y1, x0:x1] = COLORS["border"]
            img[y0:y1, x0:x0+2] = COLORS["border"]
            img[y0:y1, x1-2:x1] = COLORS["border"]

    # Draw goal
    gy, gx = goal_pos
    y0, y1 = gy * cell_size + 4, (gy + 1) * cell_size - 4
    x0, x1 = gx * cell_size + 4, (gx + 1) * cell_size - 4
    img[y0:y1, x0:x1] = COLORS["goal"]

    # Draw agent
    if agent_pos:
        ay, ax = agent_pos
        cy = ay * cell_size + cell_size // 2
        cx = ax * cell_size + cell_size // 2
        r = cell_size // 3

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    py, px = cy + dy, cx + dx
                    if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                        img[py, px] = COLORS["agent"]

    return img


def save_two_path_png(
    grid,
    trajectory,
    goal_pos,
    blocker_pos,
    out_path,
    cell_size=64,
):
    """Save trajectory as static PNG showing full path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    height = len(grid)
    width = len(grid[0])

    COLORS = {
        "wall": (100, 100, 100),
        "empty": (50, 50, 50),
        "goal": (0, 255, 0),
        "path": (100, 100, 255),  # Blue for trajectory
        "blocker": (255, 100, 100),  # Red-ish for blocker
        "border": (128, 128, 128),
        "start": (255, 200, 0),  # Yellow for start
    }

    img = np.zeros((height * cell_size, width * cell_size, 3), dtype=np.uint8)
    trajectory_set = set(trajectory)

    for y in range(height):
        for x in range(width):
            y0, y1 = y * cell_size, (y + 1) * cell_size
            x0, x1 = x * cell_size, (x + 1) * cell_size

            # Determine cell color
            if grid[y, x] == CELL_WALL:
                if (y, x) == blocker_pos:
                    color = COLORS["blocker"]
                else:
                    color = COLORS["wall"]
            elif (y, x) in trajectory_set:
                color = COLORS["path"]
            else:
                color = COLORS["empty"]

            # Fill cell
            img[y0:y1, x0:x1] = color

            # Draw border
            img[y0:y0+2, x0:x1] = COLORS["border"]
            img[y1-2:y1, x0:x1] = COLORS["border"]
            img[y0:y1, x0:x0+2] = COLORS["border"]
            img[y0:y1, x1-2:x1] = COLORS["border"]

    # Draw start marker (yellow circle)
    if trajectory:
        sy, sx = trajectory[0]
        cy = sy * cell_size + cell_size // 2
        cx = sx * cell_size + cell_size // 2
        r = cell_size // 4
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    py, px = cy + dy, cx + dx
                    if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                        img[py, px] = COLORS["start"]

    # Draw goal (green square)
    gy, gx = goal_pos
    y0, y1 = gy * cell_size + 4, (gy + 1) * cell_size - 4
    x0, x1 = gx * cell_size + 4, (gx + 1) * cell_size - 4
    img[y0:y1, x0:x1] = COLORS["goal"]

    # Save PNG
    Image.fromarray(img).save(out_path)

    return out_path


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", "-o", default="outputs/two_path_viz")
    parser.add_argument("--distances", nargs="+", type=int, default=[2, 3, 4])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Generating Two-Path Trajectory Visualizations")
    print("=" * 60)

    # Generate visualizations for different configurations
    configs = []

    for dist in args.distances:
        for blocked_side in ["left", "right"]:
            configs.append({
                "blocker_distance": dist,
                "blocked_side": blocked_side,
            })

    for config in configs:
        dist = config["blocker_distance"]
        blocked = config["blocked_side"]

        print(f"\nGenerating: distance={dist}, blocked={blocked}")

        # Generate grid
        grid, agent_pos, goal_pos, blocker_pos = generate_simple_two_path_grid(
            width=11,
            height=8,  # Slightly taller for more corridor
            blocker_distance=dist,
            blocked_side=blocked,
        )

        # R1 chooses correctly: RIGHT if left blocked, LEFT if right blocked
        first_action = "RIGHT" if blocked == "left" else "LEFT"

        # Simulate trajectory
        trajectory = simulate_trajectory(grid, agent_pos, first_action, goal_pos)

        # Save GIF
        filename = f"r1_dist{dist}_{blocked}blocked.gif"
        out_path = output_dir / filename

        save_two_path_gif(
            grid,
            trajectory,
            goal_pos,
            blocker_pos,
            out_path,
            fps=2,
            cell_size=48,
        )

        print(f"  Saved: {out_path}")
        print(f"  Trajectory length: {len(trajectory)} steps")
        print(f"  First action: {first_action} (avoiding {blocked} blocked path)")

    print("\n" + "=" * 60)
    print(f"All visualizations saved to: {output_dir}")
    print("=" * 60)

    # Also create a comparison showing the wrong choice
    print("\n\nGenerating comparison (wrong choice)...")

    # Show what happens if model chooses the blocked path
    grid, agent_pos, goal_pos, blocker_pos = generate_simple_two_path_grid(
        width=11,
        height=8,
        blocker_distance=2,
        blocked_side="left",
    )

    # Wrong choice: LEFT when left is blocked
    wrong_trajectory = simulate_trajectory(grid, agent_pos, "LEFT", goal_pos)

    out_path = output_dir / "wrong_choice_leftblocked.gif"
    save_two_path_gif(
        grid,
        wrong_trajectory,
        goal_pos,
        blocker_pos,
        out_path,
        fps=2,
        cell_size=48,
    )
    print(f"  Saved: {out_path}")
    print(f"  This shows what happens when model chooses blocked path")


if __name__ == "__main__":
    main()
