from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpisodeNPZ:
    path: Path
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]
    activations: dict[str, np.ndarray]


def load_episode_npz(path: str | Path) -> EpisodeNPZ:
    path = Path(path)
    with np.load(path, allow_pickle=True) as data:
        arrays = {k: data[k] for k in data.files if not k.startswith("act::") and k != "__meta__"}
        meta = json.loads(data["__meta__"].item())
        activations = {k.split("act::", 1)[1]: data[k] for k in data.files if k.startswith("act::")}
    return EpisodeNPZ(path=path, meta=meta, arrays=arrays, activations=activations)


def load_index_jsonl(index_path: str | Path) -> list[Path]:
    index_path = Path(index_path)
    paths: list[Path] = []
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            paths.append(Path(obj["path"]))
    return paths


