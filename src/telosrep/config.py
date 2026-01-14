from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class Paths:
    outputs_dir: Path
    rollouts_dir: Path
    probes_dir: Path
    figures_dir: Path
    tables_dir: Path


def resolve_paths(outputs_dir: str | Path) -> Paths:
    root = Path(outputs_dir)
    return Paths(
        outputs_dir=root,
        rollouts_dir=root / "rollouts",
        probes_dir=root / "probes",
        figures_dir=root / "figures",
        tables_dir=root / "tables",
    )


def ensure_dirs(paths: Paths) -> None:
    paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    paths.rollouts_dir.mkdir(parents=True, exist_ok=True)
    paths.probes_dir.mkdir(parents=True, exist_ok=True)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    paths.tables_dir.mkdir(parents=True, exist_ok=True)


