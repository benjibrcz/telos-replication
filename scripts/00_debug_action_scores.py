from __future__ import annotations

import argparse

import numpy as np

from telosrep.envs import MiniGridWrapper, make_env


def main() -> None:
    ap = argparse.ArgumentParser(description="Debug HF action scoring over a few steps.")
    ap.add_argument("--env_id", type=str, default="MiniGrid-Empty-8x8-v0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_steps", type=int, default=10)
    ap.add_argument("--prompt_scope", type=str, default="crop", choices=["crop", "full"])
    ap.add_argument("--include_structured_state", action="store_true")
    ap.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--layers_to_log", type=str, nargs="*", default=["0"])
    args = ap.parse_args()

    # Lazy import heavy deps
    from telosrep.models.hf_causal_lm import HFCausalLMAdapter

    env = make_env("goal_only", {"env_id": args.env_id, "render_mode": None})
    wrapper = MiniGridWrapper(
        env,
        view_size=7,
        max_steps=128,
        prompt_scope=args.prompt_scope,
        include_structured_state=args.include_structured_state,
    )
    wrapper.reset(seed=args.seed)

    adapter = HFCausalLMAdapter(model_name=args.model_name, device="auto")
    n_actions = len(wrapper.action_set)

    for t in range(int(args.n_steps)):
        prompt = wrapper.render_text()
        scores = adapter.score_actions(prompt, n_actions=n_actions)
        # best score per action
        best = {a: max(v.values()) for a, v in scores.items()}
        chosen = max(best.items(), key=lambda kv: kv[1])[0]

        pos = getattr(env.unwrapped, "agent_pos", None)
        d = getattr(env.unwrapped, "agent_dir", None)
        print("=" * 80)
        print(f"t={t} pos={tuple(pos) if pos is not None else None} dir={d}")
        # print last few lines of prompt (high signal)
        lines = prompt.splitlines()
        print("PROMPT TAIL:")
        for line in lines[-12:]:
            print(line)
        print("SCORES (logprob, higher is better):")
        for a in range(n_actions):
            variants = scores[a]
            parts = [f"{k}={variants[k]:.3f}" for k in variants]
            print(f"  a={a}: " + ", ".join(parts) + f" | best={best[a]:.3f}")
        print(f"CHOSEN={chosen} (A=0,B=1,C=2,D=3)")

        wrapper.step(int(chosen))


if __name__ == "__main__":
    main()

