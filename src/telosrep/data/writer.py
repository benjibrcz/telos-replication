from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .schema import EpisodeRecord, stack_episode_steps


def write_episode_npz(ep: EpisodeRecord, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays = stack_episode_steps(ep.steps)
    meta: dict[str, Any] = {
        "episode_id": ep.episode_id,
        "env_id": ep.env_id,
        "task_id": ep.task_id,
        "transform_id": ep.transform_id,
        "seed": ep.seed,
        "T": len(ep.steps),
        **ep.meta,
    }

    out_path = out_dir / f"{ep.episode_id}.npz"
    # Store metadata JSON as a 0-d object array for simple loading.
    arrays["__meta__"] = np.array(json.dumps(meta), dtype=object)
    np.savez_compressed(out_path, **arrays)
    return out_path


def write_index_jsonl(index_path: str | Path, episode_paths: list[Path]) -> None:
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    # Merge with existing index (append without duplicates).
    existing: set[str] = set()
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    existing.add(str(obj["path"]))
                except Exception:
                    # tolerate partial/corrupted lines
                    continue

    merged = list(existing) + [str(p) for p in episode_paths if str(p) not in existing]
    with index_path.open("w", encoding="utf-8") as f:
        for p in merged:
            f.write(json.dumps({"path": p}) + "\n")


