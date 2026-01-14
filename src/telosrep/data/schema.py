from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class StepRecord:
    episode_id: str
    t: int
    env_id: str
    task_id: str
    transform_id: str

    obs_text: str

    # Ground-truth grid labels (view_size x view_size), integers.
    grid_gt: np.ndarray  # shape (V, V), dtype int16/int32

    action: int
    reward: float
    done: bool

    # Optional full-grid labels (env height x env width). Useful for analysis/visualization.
    grid_full_gt: np.ndarray | None = None

    # Optional convenience fields
    agent_pos: tuple[int, int] | None = None
    goal_pos: tuple[int, int] | None = None

    # Activations: layer_name -> vector [d_model]
    activations: dict[str, np.ndarray] = field(default_factory=dict)

    # Optional: logits/logprobs for action tokens etc.
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeRecord:
    episode_id: str
    env_id: str
    task_id: str
    transform_id: str
    seed: int
    steps: list[StepRecord]
    meta: dict[str, Any] = field(default_factory=dict)


def stack_episode_steps(steps: list[StepRecord]) -> dict[str, Any]:
    """
    Convert list[StepRecord] to arrays suitable for saving in .npz.
    Keeps activations as a dict of arrays: layer -> [T, D].
    """
    if not steps:
        raise ValueError("Cannot stack empty episode.")

    T = len(steps)
    grid = np.stack([s.grid_gt for s in steps], axis=0)  # [T, V, V]
    # Optional: full grid (may be None for some/most runs)
    has_full = any(s.grid_full_gt is not None for s in steps)
    grid_full = None
    if has_full:
        # Find a reference shape from the first available full grid.
        ref = next(s.grid_full_gt for s in steps if s.grid_full_gt is not None)
        grid_full = np.stack(
            [(s.grid_full_gt if s.grid_full_gt is not None else np.full_like(ref, -1)) for s in steps],
            axis=0,
        )  # [T, H, W]
    actions = np.array([s.action for s in steps], dtype=np.int16)
    rewards = np.array([s.reward for s in steps], dtype=np.float32)
    dones = np.array([s.done for s in steps], dtype=np.bool_)
    ts = np.array([s.t for s in steps], dtype=np.int32)
    obs_text = np.array([s.obs_text for s in steps], dtype=object)

    # activations: union of keys, missing -> NaN rows
    layer_keys: set[str] = set()
    for s in steps:
        layer_keys |= set(s.activations.keys())
    activations: dict[str, np.ndarray] = {}
    for k in sorted(layer_keys):
        vecs = [s.activations.get(k) for s in steps]
        if all(v is None for v in vecs):
            continue
        D = next(v.shape[0] for v in vecs if v is not None)
        arr = np.full((T, D), np.nan, dtype=np.float32)
        for i, v in enumerate(vecs):
            if v is None:
                continue
            arr[i] = v.astype(np.float32, copy=False)
        activations[k] = arr

    out: dict[str, Any] = {
        "t": ts,
        "obs_text": obs_text,
        "grid_gt": grid.astype(np.int16, copy=False),
        "action": actions,
        "reward": rewards,
        "done": dones,
    }
    if grid_full is not None:
        out["grid_full_gt"] = grid_full.astype(np.int16, copy=False)
    # store as a nested dict-like via np.savez (requires flattening keys)
    for k, v in activations.items():
        out[f"act::{k}"] = v
    return out


