from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from telosrep.config import ensure_dirs, load_yaml, resolve_paths
from telosrep.data.datasets import build_grid_examples_from_rollouts
from telosrep.data.reader import load_episode_npz, load_index_jsonl


def _split_by_episode(episode_paths: list[Path], seed: int) -> dict[str, list[Path]]:
    rng = np.random.default_rng(seed)
    paths = list(episode_paths)
    rng.shuffle(paths)
    n = len(paths)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    return {"train": paths[:n_train], "val": paths[n_train : n_train + n_val], "test": paths[n_train + n_val :]}


def _infer_layer(first_ep: Path) -> str:
    ep = load_episode_npz(first_ep)
    if ep.activations:
        return sorted(ep.activations.keys())[0]
    return "dummy"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--index", type=str, default=None)
    ap.add_argument("--layer", type=str, default=None, help="Activation layer key, e.g. layer_12 or dummy")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed

    paths = resolve_paths(cfg["outputs_dir"])
    ensure_dirs(paths)

    index_path = Path(args.index) if args.index else (paths.rollouts_dir / "index.jsonl")
    episode_paths = load_index_jsonl(index_path)
    if not episode_paths:
        raise RuntimeError(f"No episodes found in index: {index_path}")

    layer = args.layer or _infer_layer(episode_paths[0])

    splits = _split_by_episode(episode_paths, seed=int(cfg.get("seed", 0)))
    out_dir = paths.probes_dir / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {"layer": layer, "splits": {k: len(v) for k, v in splits.items()}, "index_path": str(index_path)}
    (out_dir / "grid_dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for split, eps in splits.items():
        X, Y = build_grid_examples_from_rollouts(eps, layer=layer)
        out_path = out_dir / f"grid_{layer}_{split}.npz"
        np.savez_compressed(out_path, x=X, y=Y)
        print(f"Wrote {split}: {out_path}  X={X.shape}  Y={Y.shape}")


if __name__ == "__main__":
    main()


