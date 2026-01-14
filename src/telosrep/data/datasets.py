from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .reader import load_episode_npz


@dataclass(frozen=True)
class GridProbeExample:
    x: torch.Tensor  # [D]
    y: torch.Tensor  # [V, V]


class GridProbeDataset(Dataset):
    """
    Dataset for decoded-grid probing:
      x = activation vector at time t (one layer)
      y = grid labels [V, V]

    Stored as a simple .npz shard (created by scripts/02_build_datasets.py).
    """

    def __init__(self, dataset_npz: str | Path):
        dataset_npz = Path(dataset_npz)
        with np.load(dataset_npz, allow_pickle=True) as data:
            self.x = torch.from_numpy(data["x"]).float()  # [N, D]
            self.y = torch.from_numpy(data["y"]).long()  # [N, V, V]

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> GridProbeExample:
        return GridProbeExample(x=self.x[idx], y=self.y[idx])


def build_grid_examples_from_rollouts(
    episode_paths: list[Path],
    layer: str,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for p in episode_paths:
        ep = load_episode_npz(p)
        if layer not in ep.activations:
            raise KeyError(f"Layer '{layer}' not found in {p}. Available: {list(ep.activations.keys())}")
        x = ep.activations[layer]  # [T, D]
        y = ep.arrays["grid_gt"]  # [T, V, V]
        xs.append(x)
        ys.append(y)
    X = np.concatenate(xs, axis=0).astype(np.float32, copy=False)
    Y = np.concatenate(ys, axis=0).astype(np.int64, copy=False)
    return X, Y


