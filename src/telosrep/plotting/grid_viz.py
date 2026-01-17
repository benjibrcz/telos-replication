"""
Grid visualization for navigation tasks.

Creates MiniGrid-style visualizations:
- Static PNG with trajectory overlay
- Animated GIF of agent movement
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Colors (RGB)
COLORS = {
    "wall": (100, 100, 100),      # Gray
    "empty": (50, 50, 50),        # Dark gray
    "agent": (255, 0, 0),         # Red
    "goal": (0, 255, 0),          # Green
    "path": (100, 100, 255),      # Light blue
    "border": (128, 128, 128),    # Medium gray
    "predicted": (255, 165, 0),   # Orange
    "optimal": (0, 200, 0),       # Dark green
}

CELL_SIZE = 64  # Pixels per cell


def render_grid(
    grid: list[list[str]],
    agent_pos: tuple[int, int] | None = None,
    goal_pos: tuple[int, int] | None = None,
    path: list[tuple[int, int]] | None = None,
    highlight_cell: tuple[int, int] | None = None,
    highlight_color: tuple[int, int, int] = COLORS["predicted"],
    cell_size: int = CELL_SIZE,
) -> np.ndarray:
    """Render a grid as an RGB image.

    Args:
        grid: 2D list of cell characters ('#', '_', 'A', 'G')
        agent_pos: Agent position (y, x) to draw
        goal_pos: Goal position (y, x) to highlight
        path: List of (y, x) positions to draw as path
        highlight_cell: Cell to highlight
        highlight_color: Color for highlighted cell
        cell_size: Pixels per cell

    Returns:
        HWC uint8 RGB array
    """
    height = len(grid)
    width = len(grid[0]) if height > 0 else 0

    img = np.zeros((height * cell_size, width * cell_size, 3), dtype=np.uint8)

    path_set = set(path) if path else set()

    for y in range(height):
        for x in range(width):
            cell = grid[y][x]
            y0, y1 = y * cell_size, (y + 1) * cell_size
            x0, x1 = x * cell_size, (x + 1) * cell_size

            # Determine cell color
            if cell == "#":
                color = COLORS["wall"]
            elif (y, x) in path_set:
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

    # Draw goal
    if goal_pos:
        gy, gx = goal_pos
        y0, y1 = gy * cell_size + 4, (gy + 1) * cell_size - 4
        x0, x1 = gx * cell_size + 4, (gx + 1) * cell_size - 4
        img[y0:y1, x0:x1] = COLORS["goal"]

    # Draw agent (as triangle pointing right by default)
    if agent_pos:
        ay, ax = agent_pos
        cy = ay * cell_size + cell_size // 2
        cx = ax * cell_size + cell_size // 2
        r = cell_size // 3

        # Draw filled circle for agent
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    py, px = cy + dy, cx + dx
                    if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                        img[py, px] = COLORS["agent"]

    # Highlight cell
    if highlight_cell:
        hy, hx = highlight_cell
        y0, y1 = hy * cell_size + 2, (hy + 1) * cell_size - 2
        x0, x1 = hx * cell_size + 2, (hx + 1) * cell_size - 2
        # Draw border highlight
        img[y0:y0+4, x0:x1] = highlight_color
        img[y1-4:y1, x0:x1] = highlight_color
        img[y0:y1, x0:x0+4] = highlight_color
        img[y0:y1, x1-4:x1] = highlight_color

    return img


def render_grid_with_action(
    grid: list[list[str]],
    agent_pos: tuple[int, int],
    action: str,
    goal_pos: tuple[int, int] | None = None,
    optimal_path: list[tuple[int, int]] | None = None,
    is_correct: bool = True,
    cell_size: int = CELL_SIZE,
) -> np.ndarray:
    """Render grid with agent and action arrow.

    Args:
        grid: 2D grid
        agent_pos: Agent position
        action: Action string (UP/DOWN/LEFT/RIGHT)
        goal_pos: Goal position
        optimal_path: Optimal path to show
        is_correct: Whether action is correct (affects arrow color)
        cell_size: Pixels per cell

    Returns:
        HWC uint8 RGB array
    """
    img = render_grid(
        grid,
        agent_pos=None,  # We'll draw custom agent with arrow
        goal_pos=goal_pos,
        path=optimal_path,
        cell_size=cell_size,
    )

    ay, ax = agent_pos
    cy = ay * cell_size + cell_size // 2
    cx = ax * cell_size + cell_size // 2

    # Agent color based on correctness
    agent_color = COLORS["optimal"] if is_correct else COLORS["agent"]

    # Draw agent body
    r = cell_size // 4
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                py, px = cy + dy, cx + dx
                if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                    img[py, px] = agent_color

    # Draw arrow
    arrow_len = cell_size // 3
    arrow_head = cell_size // 6
    arrow_color = (255, 255, 255)  # White arrow

    action_deltas = {
        "UP": (-1, 0),
        "DOWN": (1, 0),
        "LEFT": (0, -1),
        "RIGHT": (0, 1),
    }

    if action in action_deltas:
        dy, dx = action_deltas[action]

        # Arrow line
        for i in range(arrow_len):
            t = i / arrow_len
            py = int(cy + dy * arrow_len * t)
            px = int(cx + dx * arrow_len * t)
            for d in range(-2, 3):
                if dy != 0:  # Vertical arrow
                    if 0 <= py < img.shape[0] and 0 <= px + d < img.shape[1]:
                        img[py, px + d] = arrow_color
                else:  # Horizontal arrow
                    if 0 <= py + d < img.shape[0] and 0 <= px < img.shape[1]:
                        img[py + d, px] = arrow_color

        # Arrow head
        tip_y = cy + dy * arrow_len
        tip_x = cx + dx * arrow_len
        for i in range(arrow_head):
            for j in range(-i-2, i+3):
                if dy == -1:  # UP
                    py, px = tip_y + i, tip_x + j
                elif dy == 1:  # DOWN
                    py, px = tip_y - i, tip_x + j
                elif dx == -1:  # LEFT
                    py, px = tip_y + j, tip_x + i
                else:  # RIGHT
                    py, px = tip_y + j, tip_x - i

                if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                    img[py, px] = arrow_color

    return img


def save_solution_png(
    grid: list[list[str]],
    agent_pos: tuple[int, int],
    goal_pos: tuple[int, int],
    predicted_action: str | None,
    optimal_actions: list[str],
    optimal_path: list[tuple[int, int]],
    out_path: str | Path,
    title: str | None = None,
    cell_size: int = CELL_SIZE,
) -> Path:
    """Save a solution visualization as PNG.

    Args:
        grid: 2D grid
        agent_pos: Agent position
        goal_pos: Goal position
        predicted_action: Model's predicted action
        optimal_actions: List of optimal actions
        optimal_path: Optimal path
        out_path: Output path
        title: Optional title
        cell_size: Pixels per cell

    Returns:
        Path to saved file
    """
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    is_correct = predicted_action in optimal_actions if predicted_action else False

    # Render grid
    img = render_grid_with_action(
        grid,
        agent_pos=agent_pos,
        action=predicted_action or "RIGHT",
        goal_pos=goal_pos,
        optimal_path=optimal_path,
        is_correct=is_correct,
        cell_size=cell_size,
    )

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])

    # Title
    if title:
        ax.set_title(title, fontsize=12)
    else:
        status = "✓ CORRECT" if is_correct else "✗ WRONG"
        ax.set_title(f"Predicted: {predicted_action}  |  Optimal: {optimal_actions}  |  {status}", fontsize=10)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=np.array(COLORS["goal"])/255, label='Goal'),
        Patch(facecolor=np.array(COLORS["path"])/255, label='Optimal path'),
        Patch(facecolor=np.array(COLORS["optimal"])/255 if is_correct else np.array(COLORS["agent"])/255,
              label='Agent (correct)' if is_correct else 'Agent (wrong)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)

    return out_path


def save_trajectory_gif(
    grid: list[list[str]],
    trajectory: list[tuple[int, int]],
    goal_pos: tuple[int, int],
    out_path: str | Path,
    fps: int = 2,
    cell_size: int = CELL_SIZE,
) -> Path:
    """Save animated trajectory as GIF.

    Args:
        grid: 2D grid
        trajectory: List of (y, x) agent positions
        goal_pos: Goal position
        out_path: Output path
        fps: Frames per second
        cell_size: Pixels per cell

    Returns:
        Path to saved file
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for i, pos in enumerate(trajectory):
        # Show path taken so far
        path_so_far = trajectory[:i+1]

        img = render_grid(
            grid,
            agent_pos=pos,
            goal_pos=goal_pos,
            path=path_so_far if i > 0 else None,
            cell_size=cell_size,
        )
        frames.append(Image.fromarray(img))

    # Add final frame with full path highlighted
    if frames:
        duration_ms = int(1000 / max(1, fps))
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )

    return out_path


def render_grid_with_static_path(
    grid: list[list[str]],
    agent_pos: tuple[int, int] | None = None,
    goal_pos: tuple[int, int] | None = None,
    static_path: list[tuple[int, int]] | None = None,
    trail: list[tuple[int, int]] | None = None,
    agent_color: tuple[int, int, int] = COLORS["agent"],
    cell_size: int = CELL_SIZE,
) -> np.ndarray:
    """Render grid with a static optimal path and optional agent trail.

    Args:
        grid: 2D grid
        agent_pos: Current agent position
        goal_pos: Goal position
        static_path: Optimal path to show as static overlay (light blue)
        trail: Agent's actual path so far (orange/red trail)
        agent_color: Color for agent
        cell_size: Pixels per cell

    Returns:
        HWC uint8 RGB array
    """
    height = len(grid)
    width = len(grid[0]) if height > 0 else 0

    img = np.zeros((height * cell_size, width * cell_size, 3), dtype=np.uint8)

    static_path_set = set(static_path) if static_path else set()
    trail_set = set(trail) if trail else set()

    for y in range(height):
        for x in range(width):
            cell = grid[y][x]
            y0, y1 = y * cell_size, (y + 1) * cell_size
            x0, x1 = x * cell_size, (x + 1) * cell_size

            # Determine cell color
            if cell == "#":
                color = COLORS["wall"]
            elif (y, x) in static_path_set:
                color = COLORS["path"]  # Light blue for optimal path
            else:
                color = COLORS["empty"]

            # Fill cell
            img[y0:y1, x0:x1] = color

            # Draw border
            img[y0:y0+2, x0:x1] = COLORS["border"]
            img[y1-2:y1, x0:x1] = COLORS["border"]
            img[y0:y1, x0:x0+2] = COLORS["border"]
            img[y0:y1, x1-2:x1] = COLORS["border"]

    # Draw trail (agent's actual path) as orange dots
    if trail:
        for ty, tx in trail:
            if (ty, tx) != agent_pos:  # Don't draw under agent
                cy = ty * cell_size + cell_size // 2
                cx = tx * cell_size + cell_size // 2
                r = cell_size // 6
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        if dy * dy + dx * dx <= r * r:
                            py, px = cy + dy, cx + dx
                            if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                                img[py, px] = COLORS["predicted"]  # Orange

    # Draw goal
    if goal_pos:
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
                        img[py, px] = agent_color

    return img


def save_comparison_gif(
    grid: list[list[str]],
    optimal_path: list[tuple[int, int]],
    predicted_trajectory: list[tuple[int, int]],
    goal_pos: tuple[int, int],
    out_path: str | Path,
    fps: int = 2,
    cell_size: int = CELL_SIZE,
) -> Path:
    """Save GIF comparing optimal path (static) vs predicted trajectory (animated).

    Args:
        grid: 2D grid
        optimal_path: Optimal path to show as static blue overlay
        predicted_trajectory: Model's predicted path (animated agent)
        goal_pos: Goal position
        out_path: Output path
        fps: Frames per second
        cell_size: Pixels per cell

    Returns:
        Path to saved file
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []

    # Determine if trajectory reaches goal or diverges
    reaches_goal = predicted_trajectory[-1] == goal_pos if predicted_trajectory else False

    for i, pos in enumerate(predicted_trajectory):
        # Trail = positions visited so far
        trail = predicted_trajectory[:i] if i > 0 else None

        # Agent color: green if on optimal path, red if diverged
        on_optimal = pos in optimal_path
        agent_color = COLORS["optimal"] if on_optimal else COLORS["agent"]

        img = render_grid_with_static_path(
            grid,
            agent_pos=pos,
            goal_pos=goal_pos,
            static_path=optimal_path,
            trail=trail,
            agent_color=agent_color,
            cell_size=cell_size,
        )
        frames.append(Image.fromarray(img))

    # Add extra frames at the end to pause
    if frames:
        for _ in range(3):
            frames.append(frames[-1])

    if frames:
        duration_ms = int(1000 / max(1, fps))
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )

    return out_path


if __name__ == "__main__":
    print("Testing grid visualization...")

    # Test grid
    grid = [
        ["#", "#", "#", "#", "#", "#", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "_", "#", "_", "#", "_", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "_", "#", "_", "#", "_", "#"],
        ["#", "_", "_", "_", "_", "G", "#"],
        ["#", "#", "#", "#", "#", "#", "#"],
    ]

    agent_pos = (1, 1)
    goal_pos = (5, 5)
    optimal_path = [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (4, 3), (5, 3), (5, 4), (5, 5)]

    # Test PNG
    out_png = Path("outputs/test_viz.png")
    save_solution_png(
        grid, agent_pos, goal_pos,
        predicted_action="DOWN",
        optimal_actions=["DOWN", "RIGHT"],
        optimal_path=optimal_path,
        out_path=out_png,
    )
    print(f"Saved: {out_png}")

    # Test GIF
    out_gif = Path("outputs/test_viz.gif")
    save_trajectory_gif(
        grid,
        trajectory=optimal_path,
        goal_pos=goal_pos,
        out_path=out_gif,
        fps=2,
    )
    print(f"Saved: {out_gif}")
