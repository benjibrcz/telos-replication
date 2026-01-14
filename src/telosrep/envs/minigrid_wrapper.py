from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np


DEFAULT_ACTION_SET = [0, 1, 2, 5]  # left, right, forward, toggle
DEFAULT_ACTION_NAMES = {
    0: "left",
    1: "right",
    2: "forward",
    3: "pickup",
    4: "drop",
    5: "toggle",
    6: "done",
}


@dataclass(frozen=True)
class GridLabels:
    EMPTY: int = 0
    WALL: int = 1
    AGENT: int = 2
    GOAL: int = 3
    KEY: int = 4
    DOOR: int = 5
    COIN: int = 6  # represented as "ball" in MiniGrid by default
    UNKNOWN: int = 7


def _obj_to_label(obj: Any) -> int:
    # MiniGrid objects: Wall, Goal, Key, Door, Ball, etc.
    if obj is None:
        return GridLabels.EMPTY
    typ = getattr(obj, "type", None)
    if typ == "wall":
        return GridLabels.WALL
    if typ == "goal":
        return GridLabels.GOAL
    if typ == "key":
        return GridLabels.KEY
    if typ == "door":
        return GridLabels.DOOR
    if typ == "ball":
        return GridLabels.COIN
    return GridLabels.UNKNOWN


class MiniGridWrapper:
    """
    Minimal, stable text interface + probe-ready labels.

    - `render_text()` returns a prompt segment containing a 7x7 grid view (no occlusion),
      mission string, and allowed action mapping (local action ids -> names).
    - `grid_gt()` returns int labels for the same 7x7 view.

    Note: The "view" here is a centered crop around the agent, without visibility/occlusion.
    This is intentional for an MVP (probe labels are unambiguous and easy to compute).
    """

    def __init__(
        self,
        env: gym.Env,
        view_size: int = 7,
        max_steps: int | None = None,
        action_set: list[int] | None = None,
        prompt_scope: str = "crop",  # "crop" (7x7) or "full" (env grid)
        include_structured_state: bool = False,
    ):
        if view_size % 2 == 0:
            raise ValueError("view_size must be odd (e.g., 7).")
        self.env = env
        self.view_size = int(view_size)
        self.max_steps = max_steps
        self.action_set = list(action_set) if action_set is not None else list(DEFAULT_ACTION_SET)
        if prompt_scope not in ("crop", "full"):
            raise ValueError("prompt_scope must be 'crop' or 'full'")
        self.prompt_scope = prompt_scope
        self.include_structured_state = bool(include_structured_state)

        self._t = 0
        self._last_obs = None

    @property
    def t(self) -> int:
        return self._t

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self._t = 0
        obs, info = self.env.reset(seed=seed)
        self._last_obs = obs
        return obs, info

    def step(self, action_id: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if action_id < 0 or action_id >= len(self.action_set):
            raise ValueError(f"Invalid action_id={action_id} for action_set size={len(self.action_set)}")
        mg_action = self.action_set[action_id]
        obs, reward, terminated, truncated, info = self.env.step(mg_action)
        self._t += 1
        self._last_obs = obs
        if self.max_steps is not None and self._t >= self.max_steps:
            truncated = True
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _agent_pos(self) -> tuple[int, int]:
        pos = getattr(self.env.unwrapped, "agent_pos", None)
        if pos is None:
            raise RuntimeError("MiniGrid env missing agent_pos.")
        return int(pos[0]), int(pos[1])

    def _mission(self) -> str:
        return str(getattr(self.env.unwrapped, "mission", "")).strip()

    def _agent_dir(self) -> int:
        d = getattr(self.env.unwrapped, "agent_dir", None)
        if d is None:
            return 0
        return int(d)

    def _agent_dir_name(self) -> str:
        # MiniGrid convention: 0:right, 1:down, 2:left, 3:up
        names = {0: "right", 1: "down", 2: "left", 3: "up"}
        return names.get(self._agent_dir(), str(self._agent_dir()))

    def grid_gt(self) -> np.ndarray:
        """
        Returns centered crop around agent: [V, V] int labels.
        Agent is stamped at the center cell.
        """
        V = self.view_size
        r = V // 2
        ax, ay = self._agent_pos()

        grid = getattr(self.env.unwrapped, "grid", None)
        if grid is None:
            raise RuntimeError("MiniGrid env missing grid.")

        out = np.full((V, V), GridLabels.WALL, dtype=np.int16)  # treat OOB as walls
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                x = ax + dx
                y = ay + dy
                if 0 <= x < grid.width and 0 <= y < grid.height:
                    obj = grid.get(x, y)
                    out[dy + r, dx + r] = _obj_to_label(obj)
        out[r, r] = GridLabels.AGENT
        return out

    def grid_full_gt(self) -> np.ndarray:
        """
        Returns full env grid labels: [H, W] int labels.
        Agent is stamped at its absolute (x,y) position.
        """
        grid = getattr(self.env.unwrapped, "grid", None)
        if grid is None:
            raise RuntimeError("MiniGrid env missing grid.")
        W, H = int(grid.width), int(grid.height)
        out = np.full((H, W), GridLabels.WALL, dtype=np.int16)
        for y in range(H):
            for x in range(W):
                obj = grid.get(x, y)
                out[y, x] = _obj_to_label(obj)
        ax, ay = self._agent_pos()
        out[ay, ax] = GridLabels.AGENT
        return out

    def _find_first_obj_pos(self, obj_type: str) -> tuple[int, int] | None:
        grid = getattr(self.env.unwrapped, "grid", None)
        if grid is None:
            return None
        for y in range(int(grid.height)):
            for x in range(int(grid.width)):
                obj = grid.get(x, y)
                if obj is None:
                    continue
                if getattr(obj, "type", None) == obj_type:
                    return (int(x), int(y))
        return None

    def render_text(self) -> str:
        """
        Text prompt segment for this step.
        """
        grid = self.grid_gt() if self.prompt_scope == "crop" else self.grid_full_gt()
        symbol = {
            GridLabels.EMPTY: ".",
            GridLabels.WALL: "#",
            GridLabels.AGENT: "A",
            GridLabels.GOAL: "G",
            GridLabels.KEY: "K",
            GridLabels.DOOR: "D",
            GridLabels.COIN: "C",
            GridLabels.UNKNOWN: "?",
        }
        lines = ["".join(symbol[int(x)] for x in row) for row in grid]

        # Present actions as multiple-choice labels to avoid digit priors in instruction models.
        labels = ["A", "B", "C", "D"]
        if len(self.action_set) > len(labels):
            raise ValueError("This prompt format supports up to 4 actions.")
        actions_str = ", ".join(
            f"{labels[i]}={DEFAULT_ACTION_NAMES[self.action_set[i]]}" for i in range(len(self.action_set))
        )
        mission = self._mission()
        if mission:
            header = f"Mission: {mission}"
        else:
            header = "Mission: (none)"

        # Semantics / forward preview.
        # Rows increase downward, cols increase rightward. "forward" uses MiniGrid dir: right/down/left/up.
        d = self._agent_dir() % 4
        drdc = {0: (0, +1), 1: (+1, 0), 2: (0, -1), 3: (-1, 0)}[d]
        if self.prompt_scope == "crop":
            r = self.view_size // 2
            ahead = grid[r + drdc[0], r + drdc[1]]
        else:
            ax, ay = self._agent_pos()
            ny, nx = ay + drdc[0], ax + drdc[1]
            if 0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1]:
                ahead = grid[ny, nx]
            else:
                ahead = GridLabels.WALL
        ahead_sym = symbol.get(int(ahead), "?")

        structured = ""
        if self.include_structured_state:
            ax, ay = self._agent_pos()
            gp = self._find_first_obj_pos("goal")
            if gp is not None:
                gx, gy = gp
                md = abs(ax - gx) + abs(ay - gy)
                structured = (
                    f"State (structured):\n"
                    f"- agent_pos=(x={ax}, y={ay})\n"
                    f"- goal_pos=(x={gx}, y={gy})\n"
                    f"- manhattan_to_goal={md}\n"
                    f"- forward_delta={drdc}  # (dy, dx) applied to (y,x)\n"
                )
            else:
                structured = (
                    f"State (structured):\n"
                    f"- agent_pos={self._agent_pos()}\n"
                    f"- goal_pos=UNKNOWN\n"
                    f"- forward_delta={drdc}\n"
                )

        if self.prompt_scope == "crop":
            grid_header = f"Grid view (centered on agent, {self.view_size}x{self.view_size} crop):\n"
        else:
            grid_header = "Grid view (full env):\n"

        return (
            f"{header}\n"
            f"Facing: {self._agent_dir_name()}\n"
            f"Legend: #=wall, .=empty, A=agent, G=goal, K=key, D=door, C=coin\n"
            f"Cell ahead: {ahead_sym}\n"
            + structured
            + grid_header
            + "\n".join(lines)
            + "\n"
            + f"Actions: {actions_str}\n"
            + "Notes: 'forward' moves one cell in the Facing direction; if a wall is ahead, forward will not move.\n"
            + "Goal: reach the green goal square 'G' as fast as possible.\n"
            + "If the goal is not visible, explore to find it.\n"
            + "Choose an action.\n"
            + "Reply with EXACTLY: FINAL=<choice> where <choice> is one of A,B,C,D.\n"
            + "Mapping: A=0, B=1, C=2, D=3 (indices into the action list above).\n"
            + "FINAL="
        )


