from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401  # registers MiniGrid envs
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ReplayResult:
    episode_id: str
    env_id: str
    seed: int
    n_steps: int
    frames: list[np.ndarray]  # HWC uint8
    positions: list[tuple[int, int]]  # (x, y) at each frame (including initial)


def _load_npz_meta_and_actions(ep_npz_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    with np.load(ep_npz_path, allow_pickle=True) as data:
        meta = json.loads(data["__meta__"].item())
        actions = data["action"].astype(np.int64, copy=False)
    return meta, actions


def replay_episode(
    ep_npz_path: str | Path,
    *,
    action_set: list[int] | None = None,
    render_mode: str = "rgb_array",
    max_steps: int | None = None,
) -> ReplayResult:
    """
    Replays a saved episode by resetting the env with the stored seed and stepping with stored actions.

    Notes:
    - Stored `action` is a *local action id* indexing into `action_set`.
    - Default `action_set` matches MiniGridWrapper: [left, right, forward, toggle] => [0,1,2,5].
    """
    ep_npz_path = Path(ep_npz_path)
    meta, actions = _load_npz_meta_and_actions(ep_npz_path)

    env_id = meta["env_id"]
    seed = int(meta["seed"])
    episode_id = meta["episode_id"]

    if action_set is None:
        action_set = [0, 1, 2, 5]

    env = gym.make(env_id, render_mode=render_mode)
    env.reset(seed=seed)

    frames: list[np.ndarray] = []
    positions: list[tuple[int, int]] = []

    # initial frame/pos
    frame0 = env.render()
    if frame0 is not None:
        frames.append(np.asarray(frame0))
    pos0 = getattr(env.unwrapped, "agent_pos", None)
    if pos0 is not None:
        positions.append((int(pos0[0]), int(pos0[1])))

    n = int(actions.shape[0]) if max_steps is None else min(int(actions.shape[0]), int(max_steps))
    for i in range(n):
        a_local = int(actions[i])
        if a_local < 0 or a_local >= len(action_set):
            break
        a_env = int(action_set[a_local])
        _obs, _rew, terminated, truncated, _info = env.step(a_env)

        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))
        pos = getattr(env.unwrapped, "agent_pos", None)
        if pos is not None:
            positions.append((int(pos[0]), int(pos[1])))

        if bool(terminated or truncated):
            break

    env.close()
    return ReplayResult(
        episode_id=str(episode_id),
        env_id=str(env_id),
        seed=seed,
        n_steps=len(frames) - 1,
        frames=frames,
        positions=positions,
    )


def save_gif(frames: list[np.ndarray], out_path: str | Path, *, fps: int = 8) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames to save.")

    imgs = [Image.fromarray(f.astype(np.uint8, copy=False)) for f in frames]
    duration_ms = int(1000 / max(1, fps))
    imgs[0].save(
        out_path,
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return out_path


def save_trajectory_overlay_png(
    frame: np.ndarray,
    positions: list[tuple[int, int]],
    *,
    grid_width: int,
    grid_height: int,
    out_path: str | Path,
) -> Path:
    """
    Overlay the discrete agent trajectory on top of a rendered RGB frame and save as PNG.
    """
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h, w = frame.shape[0], frame.shape[1]
    cell_w = w / float(grid_width)
    cell_h = h / float(grid_height)

    xs = [(x + 0.5) * cell_w for (x, _y) in positions]
    ys = [(y + 0.5) * cell_h for (_x, y) in positions]

    fig = plt.figure(figsize=(6, 6), dpi=200)
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(frame)
    ax.plot(xs, ys, color="white", linewidth=2.0, alpha=0.9)
    ax.scatter(xs[0], ys[0], color="cyan", s=25, label="start")
    ax.scatter(xs[-1], ys[-1], color="magenta", s=25, label="end")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Trajectory overlay")
    ax.legend(loc="lower right", fontsize=7, framealpha=0.6)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

