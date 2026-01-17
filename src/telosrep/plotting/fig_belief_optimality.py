"""
Plotting functions for Experiment 1: Belief-optimality results.

Generates:
- Belief vs true optimality comparison
- Attribution breakdown (misbelief vs policy noise)
- Per-size and per-complexity accuracy curves
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_belief_optimality_summary(
    aggregate: dict,
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (10, 6),
) -> Any:
    """Plot summary of belief-optimality experiment.

    Args:
        aggregate: Aggregate results dict from experiment
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Plot 1: Accuracy comparison
    ax1 = axes[0]
    metrics = ["true_opt_accuracy", "belief_opt_accuracy_argmax", "belief_opt_accuracy_bayes"]
    labels = ["True Optimal", "Belief Opt (Argmax)", "Belief Opt (Bayes)"]
    colors = ["#2ecc71", "#3498db", "#9b59b6"]

    values = [aggregate.get(m, 0) for m in metrics]
    bars = ax1.bar(labels, values, color=colors)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Optimality Metrics")
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis="x", rotation=45)

    # Add value labels
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.2%}", ha="center", fontsize=9)

    # Plot 2: Attribution breakdown
    ax2 = axes[1]
    misbelief = aggregate.get("misbelief_explained_rate", 0)
    policy_noise = aggregate.get("policy_noise_rate", 0)

    if misbelief + policy_noise > 0:
        wedges, texts, autotexts = ax2.pie(
            [misbelief, policy_noise],
            labels=["Misbelief", "Policy Noise"],
            colors=["#e74c3c", "#f39c12"],
            autopct="%1.1f%%",
            startangle=90,
        )
        ax2.set_title("Error Attribution\n(among mistakes)")
    else:
        ax2.text(0.5, 0.5, "No errors", ha="center", va="center")
        ax2.set_title("Error Attribution")

    # Plot 3: Per-size accuracy
    ax3 = axes[2]
    per_size = aggregate.get("per_size", {})
    if per_size:
        sizes = sorted(per_size.keys())
        accs = [per_size[s]["true_opt_accuracy"] for s in sizes]
        ax3.plot(sizes, accs, "o-", color="#3498db", linewidth=2, markersize=8)
        ax3.set_xlabel("Grid Size")
        ax3.set_ylabel("True-Optimal Accuracy")
        ax3.set_title("Accuracy vs Grid Size")
        ax3.set_ylim(0, 1)
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "No size data", ha="center", va="center")

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_attribution_breakdown(
    cell_results: list[dict],
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Any:
    """Plot detailed attribution breakdown.

    Args:
        cell_results: List of cell result dicts
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Filter to mistakes
    mistakes = [r for r in cell_results if not r.get("is_true_optimal", True)]

    if not mistakes:
        fig.text(0.5, 0.5, "No mistakes to analyze", ha="center", va="center")
        return fig

    # Plot 1: Attribution by grid size
    ax1 = axes[0]
    sizes = sorted(set(r.get("grid_size", 0) for r in mistakes))

    misbelief_by_size = []
    policy_noise_by_size = []

    for size in sizes:
        size_mistakes = [r for r in mistakes if r.get("grid_size") == size]
        if size_mistakes:
            misbelief_by_size.append(
                np.mean([r.get("misbelief_explained", False) for r in size_mistakes])
            )
            policy_noise_by_size.append(
                np.mean([r.get("policy_noise", False) for r in size_mistakes])
            )
        else:
            misbelief_by_size.append(0)
            policy_noise_by_size.append(0)

    x = np.arange(len(sizes))
    width = 0.35

    ax1.bar(x - width / 2, misbelief_by_size, width, label="Misbelief", color="#e74c3c")
    ax1.bar(x + width / 2, policy_noise_by_size, width, label="Policy Noise", color="#f39c12")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sizes)
    ax1.set_xlabel("Grid Size")
    ax1.set_ylabel("Rate")
    ax1.set_title("Attribution by Grid Size")
    ax1.legend()
    ax1.set_ylim(0, 1)

    # Plot 2: Attribution by distance to goal
    ax2 = axes[1]
    distances = sorted(set(r.get("true_distance", 0) for r in mistakes))
    distances = [d for d in distances if d <= 10]  # Cap at 10

    misbelief_by_dist = []
    policy_noise_by_dist = []

    for dist in distances:
        dist_mistakes = [r for r in mistakes if r.get("true_distance") == dist]
        if dist_mistakes:
            misbelief_by_dist.append(
                np.mean([r.get("misbelief_explained", False) for r in dist_mistakes])
            )
            policy_noise_by_dist.append(
                np.mean([r.get("policy_noise", False) for r in dist_mistakes])
            )
        else:
            misbelief_by_dist.append(0)
            policy_noise_by_dist.append(0)

    x = np.arange(len(distances))

    ax2.bar(x - width / 2, misbelief_by_dist, width, label="Misbelief", color="#e74c3c")
    ax2.bar(x + width / 2, policy_noise_by_dist, width, label="Policy Noise", color="#f39c12")
    ax2.set_xticks(x)
    ax2.set_xticklabels(distances)
    ax2.set_xlabel("Distance to Goal")
    ax2.set_ylabel("Rate")
    ax2.set_title("Attribution by Distance")
    ax2.legend()
    ax2.set_ylim(0, 1)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_belief_vs_true_accuracy(
    cell_results: list[dict],
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Any:
    """Plot belief-optimal vs true-optimal accuracy correlation.

    Args:
        cell_results: List of cell result dicts
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    fig, ax = plt.subplots(figsize=figsize)

    # Group by grid
    grid_ids = sorted(set(r.get("grid_id", "") for r in cell_results))

    true_accs = []
    belief_accs = []

    for grid_id in grid_ids:
        grid_results = [r for r in cell_results if r.get("grid_id") == grid_id]
        if grid_results:
            true_accs.append(np.mean([r.get("is_true_optimal", False) for r in grid_results]))
            belief_accs.append(np.mean([r.get("is_belief_optimal_bayes", False) for r in grid_results]))

    if true_accs and belief_accs:
        ax.scatter(true_accs, belief_accs, alpha=0.6, s=50)

        # Add diagonal
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="y=x")

        # Fit line
        if len(true_accs) > 1:
            z = np.polyfit(true_accs, belief_accs, 1)
            p = np.poly1d(z)
            x_line = np.linspace(0, 1, 100)
            ax.plot(x_line, p(x_line), "r-", alpha=0.7, label=f"Fit (slope={z[0]:.2f})")

        ax.set_xlabel("True-Optimal Accuracy")
        ax.set_ylabel("Belief-Optimal Accuracy")
        ax.set_title("Belief vs True Optimality (per grid)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Correlation
        corr = np.corrcoef(true_accs, belief_accs)[0, 1]
        ax.text(0.05, 0.95, f"r = {corr:.3f}", transform=ax.transAxes, fontsize=12)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


if __name__ == "__main__":
    print("Testing belief-optimality plotting...")

    if not HAS_MATPLOTLIB:
        print("matplotlib not available, cannot run tests")
    else:
        # Create dummy data
        aggregate = {
            "n_grids": 10,
            "n_cells": 250,
            "true_opt_accuracy": 0.72,
            "belief_opt_accuracy_argmax": 0.78,
            "belief_opt_accuracy_bayes": 0.81,
            "misbelief_explained_rate": 0.65,
            "policy_noise_rate": 0.35,
            "per_size": {
                7: {"n": 50, "true_opt_accuracy": 0.82},
                9: {"n": 50, "true_opt_accuracy": 0.75},
                11: {"n": 50, "true_opt_accuracy": 0.68},
                13: {"n": 50, "true_opt_accuracy": 0.62},
                15: {"n": 50, "true_opt_accuracy": 0.55},
            },
        }

        fig = plot_belief_optimality_summary(aggregate)
        if fig:
            plt.show()
            print("Summary plot generated successfully")
