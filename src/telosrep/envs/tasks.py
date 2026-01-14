from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401  # registers envs


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    env_id: str
    max_steps: int | None = None


TASKS: dict[str, TaskSpec] = {
    # MVP: keep it simple, goal-reaching only.
    "goal_only": TaskSpec(task_id="goal_only", env_id="MiniGrid-Empty-8x8-v0", max_steps=128),
    # Later phases: instrumentality / incidental goals.
    "key_door_goal": TaskSpec(task_id="key_door_goal", env_id="MiniGrid-DoorKey-8x8-v0", max_steps=256),
    # MiniGrid has some "Fetch" variants; keep configurable via env_id if needed.
    "coin": TaskSpec(task_id="coin", env_id="MiniGrid-Empty-8x8-v0", max_steps=128),
}


def make_env(task_id: str, env_cfg: dict[str, Any]) -> gym.Env:
    """
    Create a Gymnasium MiniGrid env for a given task_id.
    env_cfg should include:
      - env_id (optional; overrides task mapping)
      - render_mode (optional)
      - max_steps (optional; env may ignore)
    """
    spec = TASKS.get(task_id)
    env_id = env_cfg.get("env_id") or (spec.env_id if spec is not None else None)
    if env_id is None:
        raise ValueError(f"Unknown task_id '{task_id}' and no env_id provided.")

    render_mode = env_cfg.get("render_mode", None)
    env = gym.make(env_id, render_mode=render_mode)
    return env


