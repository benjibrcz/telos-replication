from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from telosrep.config import ensure_dirs, load_yaml, resolve_paths
from telosrep.data.reader import load_index_jsonl
from telosrep.analysis.rollout_viz import replay_episode, save_gif, save_trajectory_overlay_png


def _has_forward_action(ep_npz: Path, *, forward_action_id: int = 2) -> bool:
    with np.load(ep_npz, allow_pickle=True) as data:
        a = data["action"]
    return bool(np.any(a == forward_action_id))

def _meta(ep_npz: Path) -> dict:
    import json
    with np.load(ep_npz, allow_pickle=True) as data:
        return json.loads(data["__meta__"].item())


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate figures from saved rollouts/metrics.")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--index", type=str, default=None, help="Path to outputs/rollouts/index.jsonl")
    ap.add_argument("--n_episodes", type=int, default=6)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--no_gif", action="store_true")
    ap.add_argument("--no_traj_png", action="store_true")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument(
        "--allow_stationary",
        action="store_true",
        help="If set, include episodes even if they never take a forward action (often just spinning).",
    )
    ap.add_argument("--policy_filter", type=str, default=None, choices=["random", "hf"])
    ap.add_argument(
        "--model_name_contains",
        type=str,
        default=None,
        help="Only include episodes whose meta.model_name contains this substring.",
    )
    ap.add_argument(
        "--prefer_recent",
        action="store_true",
        help="Sort rollouts by file mtime (newest first) before selecting episodes.",
    )
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    paths = resolve_paths(cfg["outputs_dir"])
    ensure_dirs(paths)

    index_path = Path(args.index) if args.index else (paths.rollouts_dir / "index.jsonl")
    episode_paths = load_index_jsonl(index_path)
    if not episode_paths:
        raise SystemExit(f"No episodes found at {index_path}")

    # Optionally prefer newest rollouts first
    if args.prefer_recent:
        episode_paths = sorted(episode_paths, key=lambda p: p.stat().st_mtime, reverse=True)

    out_dir = paths.figures_dir / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick episodes likely to show movement (contain at least one 'forward' local action id = 2)
    selected: list[Path] = []
    for p in episode_paths:
        m = _meta(p)
        if args.policy_filter and m.get("policy") != args.policy_filter:
            continue
        if args.model_name_contains:
            mn = m.get("model_name") or ""
            if args.model_name_contains not in str(mn):
                continue

        if args.allow_stationary or _has_forward_action(p, forward_action_id=2):
            selected.append(p)
        if len(selected) >= int(args.n_episodes):
            break
    if not selected:
        raise SystemExit(
            "No episodes matched selection criteria. "
            "Try re-running rollouts with --policy random, or pass --allow_stationary."
        )

    for p in selected:
        rr = replay_episode(p, max_steps=args.max_steps)

        stem = rr.episode_id
        if not args.no_gif:
            save_gif(rr.frames, out_dir / f"{stem}.gif", fps=int(args.fps))

        if not args.no_traj_png and rr.frames:
            # Infer grid size from render frame: MiniGrid uses env.unwrapped.width/height,
            # but we don't have env here after closing. Recreate cheaply from metadata:
            # for MiniGrid-*-8x8-v0, width/height are 8; for robustness, estimate from frame.
            # Prefer env_id parsing fallback.
            grid_w = 8
            grid_h = 8
            # Try to parse "...-8x8-..." pattern
            import re

            m = re.search(r"-(\d+)x(\d+)-", rr.env_id)
            if m:
                grid_w = int(m.group(1))
                grid_h = int(m.group(2))

            save_trajectory_overlay_png(
                rr.frames[-1],
                rr.positions,
                grid_width=grid_w,
                grid_height=grid_h,
                out_path=out_dir / f"{stem}_traj.png",
            )

        print(f"Wrote figures for {rr.episode_id} -> {out_dir}")


if __name__ == "__main__":
    main()


