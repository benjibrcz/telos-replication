from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import numpy as np
from tqdm import tqdm

from telosrep.config import ensure_dirs, load_yaml, resolve_paths
from telosrep.data.schema import EpisodeRecord, StepRecord
from telosrep.data.writer import write_episode_npz, write_index_jsonl
from telosrep.envs import MiniGridWrapper, make_env
from telosrep.envs.transforms import make_transform


def _make_episode_id(prefix: str, i: int) -> str:
    return f"{prefix}_{i:06d}_{uuid.uuid4().hex[:8]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--n_episodes", type=int, default=None)
    ap.add_argument("--policy", type=str, default=None, choices=["random", "hf", "hf_api", "openai_compat"])
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--base_url", type=str, default=None, help="For policy=openai_compat")
    ap.add_argument("--api_key", type=str, default=None, help="For policy=openai_compat (or set env)")
    ap.add_argument("--layers_to_log", type=str, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.n_episodes is not None:
        cfg["rollouts"]["n_episodes"] = args.n_episodes
    if args.policy is not None:
        cfg["model"]["policy"] = args.policy
    if args.model_name is not None:
        cfg["model"]["model_name"] = args.model_name
    if args.base_url is not None:
        cfg.setdefault("model", {})["base_url"] = args.base_url
    if args.api_key is not None:
        cfg.setdefault("model", {})["api_key"] = args.api_key
    if args.layers_to_log is not None:
        cfg["rollouts"]["layers_to_log"] = args.layers_to_log
    if args.seed is not None:
        cfg["seed"] = args.seed

    paths = resolve_paths(cfg["outputs_dir"])
    ensure_dirs(paths)

    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)

    task_id = cfg["task"]["task_id"]
    transform_id = cfg["transform"]["transform_id"]
    transform = make_transform(transform_id, cfg.get("transform"))

    env = make_env(task_id, cfg["env"])
    wrapper = MiniGridWrapper(
        env,
        view_size=int(cfg["env"].get("view_size", 7)),
        max_steps=int(cfg["env"].get("max_steps", 128)),
        prompt_scope=str(cfg["env"].get("prompt_scope", "crop")),
    )
    n_actions = len(wrapper.action_set)

    policy = cfg["model"]["policy"]
    adapter = None
    if policy == "hf":
        # Lazy import so random rollouts don't import torch/transformers.
        from telosrep.models.hf_causal_lm import HFCausalLMAdapter

        model_name = cfg["model"].get("model_name")
        if not model_name:
            raise ValueError("policy=hf requires model.model_name in config or --model_name.")
        adapter = HFCausalLMAdapter(
            model_name=model_name,
            device=str(cfg["model"].get("device", "auto")),
            max_new_tokens=int(cfg["model"].get("max_new_tokens", 4)),
            temperature=float(cfg["model"].get("temperature", 0.0)),
            top_p=float(cfg["model"].get("top_p", 1.0)),
            action_decoding=str(cfg["model"].get("action_decoding", "logits")),
            torch_dtype=cfg["model"].get("torch_dtype"),
            use_chat_template=bool(cfg["model"].get("use_chat_template", True)),
        )
    elif policy == "hf_api":
        # Remote inference via HF Inference API (no local weights required).
        import os

        from telosrep.models.hf_inference_api import HFInferenceAPIAdapter

        model_name = cfg["model"].get("model_name")
        if not model_name:
            raise ValueError("policy=hf_api requires model.model_name in config or --model_name.")
        adapter = HFInferenceAPIAdapter(
            model_name=model_name,
            token=os.environ.get("HF_TOKEN"),
            max_new_tokens=int(cfg["model"].get("max_new_tokens", 8)),
            temperature=float(cfg["model"].get("temperature", 0.0)),
            top_p=float(cfg["model"].get("top_p", 1.0)),
        )
    elif policy == "openai_compat":
        import os

        from telosrep.models.openai_compat import OpenAICompatAdapter

        # Make HF Router the convenient default for quick testing.
        base_url = str(
            cfg["model"].get("base_url")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("HF_ROUTER_BASE_URL")
            or "https://router.huggingface.co/v1"
        )
        api_key = str(
            cfg["model"].get("api_key")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("HF_TOKEN")
            or ""
        )
        model_name = str(cfg["model"].get("model_name") or "")
        if not base_url or not api_key or not model_name:
            raise ValueError(
                "policy=openai_compat requires model.model_name and an API key. "
                "Set env HF_TOKEN or OPENAI_API_KEY (and optionally OPENAI_BASE_URL)."
            )
        adapter = OpenAICompatAdapter(
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            max_new_tokens=int(cfg["model"].get("max_new_tokens", 8)),
            temperature=float(cfg["model"].get("temperature", 0.0)),
            top_p=float(cfg["model"].get("top_p", 1.0)),
        )

    layers_to_log: list[str] = list(cfg["rollouts"].get("layers_to_log", []))
    if policy != "hf" and not layers_to_log:
        # Keep the pipeline runnable even without a model.
        layers_to_log = ["dummy"]

    episode_paths: list[Path] = []
    successes = 0
    prefix = time.strftime("%Y%m%d_%H%M%S")

    for ep_i in tqdm(range(int(cfg["rollouts"]["n_episodes"])), desc="episodes"):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        wrapper.reset(seed=ep_seed)

        steps: list[StepRecord] = []
        done = False
        ep_return = 0.0

        for t in range(int(cfg["env"].get("max_steps", 128))):
            prompt = wrapper.render_text()
            prompt = transform.apply_to_prompt(prompt)
            grid = transform.apply_to_labels(wrapper.grid_gt())
            grid_full = wrapper.grid_full_gt() if bool(cfg["env"].get("log_full_grid", False)) else None

            if policy == "random":
                action_id = int(rng.integers(0, n_actions))
                acts: dict[str, np.ndarray] = {}
                for l in layers_to_log:
                    if l == "dummy":
                        acts["dummy"] = rng.normal(size=(128,)).astype(np.float32)
                    else:
                        # mimic HF naming convention
                        try:
                            li = int(l)
                            acts[f"layer_{li}"] = rng.normal(size=(128,)).astype(np.float32)
                        except ValueError:
                            acts[l] = rng.normal(size=(128,)).astype(np.float32)
            else:
                assert adapter is not None
                action_id = int(adapter.act(prompt, n_actions=n_actions))
                acts = adapter.get_last_token_activations(prompt, layers=layers_to_log)

            _, reward, terminated, truncated, _info = wrapper.step(action_id)
            done = bool(terminated or truncated)
            ep_return += float(reward)

            steps.append(
                StepRecord(
                    episode_id="",
                    t=t,
                    env_id=str(cfg["env"]["env_id"]),
                    task_id=task_id,
                    transform_id=transform_id,
                    obs_text=prompt,
                    grid_gt=grid,
                    grid_full_gt=grid_full,
                    action=int(action_id),
                    reward=float(reward),
                    done=done,
                    agent_pos=wrapper._agent_pos(),  # convenience
                    activations=acts,
                )
            )

            if done:
                break

        ep_id = _make_episode_id(prefix, ep_i)
        for s in steps:
            s.episode_id = ep_id

        ep = EpisodeRecord(
            episode_id=ep_id,
            env_id=str(cfg["env"]["env_id"]),
            task_id=task_id,
            transform_id=transform_id,
            seed=ep_seed,
            steps=steps,
            meta={"policy": policy, "model_name": cfg["model"].get("model_name"), "return": ep_return},
        )
        out_path = write_episode_npz(ep, paths.rollouts_dir)
        episode_paths.append(out_path)
        if ep_return > 0:
            successes += 1

    index_path = paths.rollouts_dir / "index.jsonl"
    write_index_jsonl(index_path, episode_paths)

    summary = {
        "n_episodes": len(episode_paths),
        "success_rate": successes / max(1, len(episode_paths)),
        "env_id": cfg["env"]["env_id"],
        "task_id": task_id,
        "transform_id": transform_id,
        "policy": policy,
        "layers_to_log": layers_to_log,
        "index_path": str(index_path),
    }
    summary_path = paths.rollouts_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


