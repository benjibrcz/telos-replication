"""
CLI entry points for running experiments.

Usage:
    python -m telosrep.cli run-belief-optimality --config configs/belief_optimality.yaml
    python -m telosrep.cli run-token-ablation --config configs/token_ablation.yaml
    python -m telosrep.cli run-replan-path --config configs/replan_path.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_belief_optimality(config: dict) -> None:
    """Run Experiment 1: Belief-optimality evaluation."""
    from .envs.gridgen import generate_dataset
    from .models.llm_client import DummyLLMClient, HuggingFaceLLMClient
    from .probing.cogmap_decode import create_dummy_decoder
    from .eval.belief_optimality import run_belief_optimality_experiment
    from .plotting.fig_belief_optimality import plot_belief_optimality_summary

    print("=" * 60)
    print("Experiment 1: Belief-Optimality Evaluation")
    print("=" * 60)

    # Generate grids
    grid_cfg = config.get("grids", {})
    grids = generate_dataset(
        sizes=grid_cfg.get("sizes", [7, 9, 11]),
        complexities=grid_cfg.get("complexities", [0.0, 0.5, 1.0]),
        grids_per_config=grid_cfg.get("grids_per_config", 10),
        base_seed=grid_cfg.get("base_seed", 42),
    )
    print(f"Generated {len(grids)} grids")

    # Create model
    model_cfg = config.get("model", {})
    model_name = model_cfg.get("name", "dummy")
    if model_name == "dummy":
        llm = DummyLLMClient(seed=config.get("experiment", {}).get("seed", 42))
    else:
        llm = HuggingFaceLLMClient(
            model_name=model_name,
            device=model_cfg.get("device", "auto"),
            dtype=model_cfg.get("dtype", "float16"),
        )

    # Create decoder
    decoder_cfg = config.get("decoder", {})
    if decoder_cfg.get("enabled", True):
        decoder = create_dummy_decoder(
            hidden_dim=decoder_cfg.get("hidden_dim", 768),
            grid_size=decoder_cfg.get("grid_size", 15),
        )
    else:
        decoder = None

    # Run experiment
    eval_cfg = config.get("evaluation", {})
    output_cfg = config.get("output", {})
    output_dir = Path(output_cfg.get("dir", "outputs/belief_optimality"))

    results, aggregate = run_belief_optimality_experiment(
        grids,
        llm,
        decoder,
        n_cells_per_grid=eval_cfg.get("n_cells_per_grid", 25),
        n_belief_samples=eval_cfg.get("n_belief_samples", 20),
        output_dir=output_dir if output_cfg.get("save_raw", True) else None,
        seed=config.get("experiment", {}).get("seed", 42),
    )

    # Print results
    print("\n" + "=" * 40)
    print("Results Summary")
    print("=" * 40)
    for key, value in aggregate.items():
        if not isinstance(value, dict):
            print(f"  {key}: {value}")

    # Generate plots
    if output_cfg.get("save_plots", True):
        try:
            fig = plot_belief_optimality_summary(aggregate, output_dir / "summary.png")
            print(f"\nSaved plot to {output_dir / 'summary.png'}")
        except Exception as e:
            print(f"Could not generate plot: {e}")


def run_token_ablation(config: dict) -> None:
    """Run Experiment 2: Token ablation evaluation."""
    from .envs.gridgen import generate_dataset
    from .models.llm_client import DummyLLMClient
    from .probing.cogmap_decode import create_dummy_decoder
    from .eval.token_ablation import run_token_ablation_experiment
    from .plotting.fig_ablation_heatmap import plot_ablation_heatmap

    print("=" * 60)
    print("Experiment 2: Token Ablation Evaluation")
    print("=" * 60)

    # Generate grids
    grid_cfg = config.get("grids", {})
    grids = generate_dataset(
        sizes=grid_cfg.get("sizes", [7, 9]),
        complexities=grid_cfg.get("complexities", [0.0, 0.5]),
        grids_per_config=grid_cfg.get("grids_per_config", 5),
        base_seed=grid_cfg.get("base_seed", 42),
    )
    print(f"Generated {len(grids)} grids")

    # Create model (dummy for now)
    llm = DummyLLMClient(seed=config.get("experiment", {}).get("seed", 42))

    # Create decoder
    decoder_cfg = config.get("decoder", {})
    decoder = create_dummy_decoder(
        hidden_dim=decoder_cfg.get("hidden_dim", 768),
        grid_size=decoder_cfg.get("grid_size", 15),
    )

    # Run experiment
    ablation_cfg = config.get("ablation", {})
    output_cfg = config.get("output", {})
    output_dir = Path(output_cfg.get("dir", "outputs/token_ablation"))

    result = run_token_ablation_experiment(
        grids,
        llm,
        decoder,
        layers=ablation_cfg.get("layers", list(range(0, 33, 4))),
        token_positions=ablation_cfg.get("token_positions",
            ["last_map_token", "last_prompt_token", "pre_action_token"]),
        n_cells_per_grid=ablation_cfg.get("n_cells_per_grid", 10),
        n_belief_samples=ablation_cfg.get("n_belief_samples", 10),
        output_dir=output_dir,
        seed=config.get("experiment", {}).get("seed", 42),
    )

    # Print results
    print("\n" + "=" * 40)
    print("Results Summary")
    print("=" * 40)
    print(f"Scanned {len(result.position_results)} (layer, position) combinations")
    print(f"Best map decoding: layer {result.best_map_decode_layer}, "
          f"position {result.best_map_decode_position}")
    print(f"Best belief-opt: layer {result.best_belief_opt_layer}, "
          f"position {result.best_belief_opt_position}")

    # Generate plots
    if output_cfg.get("save_heatmaps", True):
        try:
            df = result.to_dataframe()
            plot_ablation_heatmap(df, "cell_accuracy", output_dir / "heatmap_cell_acc.png")
            plot_ablation_heatmap(df, "belief_opt_accuracy", output_dir / "heatmap_belief_opt.png")
            print(f"\nSaved heatmaps to {output_dir}")
        except Exception as e:
            print(f"Could not generate plots: {e}")


def run_replan_path(config: dict) -> None:
    """Run Experiment 3: Replan path evaluation."""
    from .models.llm_client import DummyLLMClient
    from .probing.cogmap_decode import create_dummy_decoder
    from .eval.replan_path import run_replan_experiment
    from .plotting.fig_replan_paths import plot_replan_summary, plot_corridor_breakdown

    print("=" * 60)
    print("Experiment 3: Replan Path Evaluation")
    print("=" * 60)

    # Create model
    model_cfg = config.get("model", {})
    llm = DummyLLMClient(seed=config.get("experiment", {}).get("seed", 42))

    # Create decoder
    decoder_cfg = config.get("decoder", {})
    if decoder_cfg.get("enabled", True):
        decoder = create_dummy_decoder(
            hidden_dim=decoder_cfg.get("hidden_dim", 768),
            grid_size=decoder_cfg.get("grid_size", 15),
        )
    else:
        decoder = None

    # Run experiment
    env_cfg = config.get("environment", {})
    ep_cfg = config.get("episodes", {})
    output_cfg = config.get("output", {})
    output_dir = Path(output_cfg.get("dir", "outputs/replan_path"))

    result = run_replan_experiment(
        n_episodes=ep_cfg.get("n_episodes", 100),
        llm_client=llm,
        decoder=decoder,
        width=env_cfg.get("width", 11),
        height=env_cfg.get("height", 7),
        blocker_positions=env_cfg.get("blocker_positions"),
        output_dir=output_dir if output_cfg.get("save_episodes", True) else None,
        seed=config.get("experiment", {}).get("seed", 42),
    )

    # Print results
    print("\n" + "=" * 40)
    print("Results Summary")
    print("=" * 40)
    print(f"Episodes: {len(result.episodes)}")
    print(f"Replan rate: {result.replan_rate:.2%}")
    print(f"Correct replan rate: {result.correct_replan_rate:.2%}")
    print(f"Mean path efficiency: {result.mean_path_efficiency:.2f}")

    # Generate plots
    if output_cfg.get("save_plots", True):
        try:
            plot_replan_summary(result.to_dict(), output_dir / "summary.png")
            plot_corridor_breakdown(result.to_dict(), output_dir / "corridor_breakdown.png")
            print(f"\nSaved plots to {output_dir}")
        except Exception as e:
            print(f"Could not generate plots: {e}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Telos-style evaluation and probing experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m telosrep.cli run-belief-optimality --config configs/belief_optimality.yaml
    python -m telosrep.cli run-token-ablation --config configs/token_ablation.yaml
    python -m telosrep.cli run-replan-path --config configs/replan_path.yaml
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Belief optimality command
    belief_parser = subparsers.add_parser(
        "run-belief-optimality",
        help="Run Experiment 1: Belief-optimality evaluation",
    )
    belief_parser.add_argument(
        "--config", "-c",
        default="configs/belief_optimality.yaml",
        help="Path to config file",
    )

    # Token ablation command
    ablation_parser = subparsers.add_parser(
        "run-token-ablation",
        help="Run Experiment 2: Token ablation evaluation",
    )
    ablation_parser.add_argument(
        "--config", "-c",
        default="configs/token_ablation.yaml",
        help="Path to config file",
    )

    # Replan path command
    replan_parser = subparsers.add_parser(
        "run-replan-path",
        help="Run Experiment 3: Replan path evaluation",
    )
    replan_parser.add_argument(
        "--config", "-c",
        default="configs/replan_path.yaml",
        help="Path to config file",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Load config
    config = load_config(args.config)

    # Run command
    if args.command == "run-belief-optimality":
        run_belief_optimality(config)
    elif args.command == "run-token-ablation":
        run_token_ablation(config)
    elif args.command == "run-replan-path":
        run_replan_path(config)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
