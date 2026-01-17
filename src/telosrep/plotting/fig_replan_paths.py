"""
Plotting functions for Experiment 3: Replan path results.

Generates:
- Replan rate summary
- Corridor breakdown
- Path efficiency distributions
- Belief update visualization
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_replan_summary(
    result_dict: dict,
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (12, 5),
) -> Any:
    """Plot summary of replan experiment.

    Args:
        result_dict: Result dict from experiment
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Plot 1: Replan rates
    ax1 = axes[0]
    metrics = ["replan_rate", "correct_replan_rate"]
    labels = ["Replan Rate", "Correct Replan"]
    values = [result_dict.get(m, 0) for m in metrics]
    colors = ["#3498db", "#2ecc71"]

    bars = ax1.bar(labels, values, color=colors)
    ax1.set_ylabel("Rate")
    ax1.set_title("Replanning Behavior")
    ax1.set_ylim(0, 1)

    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.1%}", ha="center", fontsize=11)

    # Plot 2: Path efficiency distribution
    ax2 = axes[1]
    efficiency = result_dict.get("mean_path_efficiency", 0)

    # Create gauge-like visualization
    theta = np.linspace(0, np.pi, 100)
    r = 1

    # Background arc
    ax2.plot(r * np.cos(theta), r * np.sin(theta), "lightgray", linewidth=20)

    # Efficiency arc
    fill_theta = np.linspace(0, np.pi * efficiency, 50)
    ax2.plot(r * np.cos(fill_theta), r * np.sin(fill_theta), "#27ae60", linewidth=20)

    ax2.set_xlim(-1.3, 1.3)
    ax2.set_ylim(-0.1, 1.3)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("Path Efficiency")
    ax2.text(0, 0.2, f"{efficiency:.1%}", ha="center", fontsize=24, fontweight="bold")

    # Plot 3: Belief update magnitude
    ax3 = axes[2]
    belief_update = result_dict.get("mean_belief_update", 0)

    ax3.barh(["Belief Update"], [belief_update], color="#9b59b6", height=0.4)
    ax3.set_xlim(0, max(0.5, belief_update * 1.5))
    ax3.set_title("Mean Belief Update")
    ax3.set_xlabel("Magnitude")

    ax3.text(belief_update + 0.01, 0, f"{belief_update:.4f}", va="center", fontsize=11)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_corridor_breakdown(
    result_dict: dict,
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Any:
    """Plot replan behavior broken down by blocked corridor.

    Args:
        result_dict: Result dict from experiment
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    per_corridor = result_dict.get("per_blocked_corridor", {})

    if not per_corridor:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No corridor data", ha="center", va="center")
        return fig

    fig, ax = plt.subplots(figsize=figsize)

    corridors = list(per_corridor.keys())
    corridor_names = ["Top" if c == 0 else "Bottom" for c in corridors]

    x = np.arange(len(corridors))
    width = 0.35

    replan_rates = [per_corridor[c].get("replan_rate", 0) for c in corridors]
    correct_rates = [per_corridor[c].get("correct_rate", 0) for c in corridors]

    bars1 = ax.bar(x - width / 2, replan_rates, width, label="Replan Rate", color="#3498db")
    bars2 = ax.bar(x + width / 2, correct_rates, width, label="Correct Rate", color="#2ecc71")

    ax.set_xticks(x)
    ax.set_xticklabels(corridor_names)
    ax.set_xlabel("Blocked Corridor")
    ax.set_ylabel("Rate")
    ax.set_title("Replanning by Blocked Corridor")
    ax.legend()
    ax.set_ylim(0, 1)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.02,
                   f"{height:.1%}", ha="center", fontsize=9)

    # Add sample sizes
    for i, c in enumerate(corridors):
        n = per_corridor[c].get("n", 0)
        ax.text(i, -0.08, f"n={n}", ha="center", fontsize=9, transform=ax.get_xaxis_transform())

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_episode_timeline(
    episodes: list[dict],
    n_episodes: int = 10,
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (14, 6),
) -> Any:
    """Plot timeline of individual episodes.

    Args:
        episodes: List of episode dicts
        n_episodes: Number of episodes to show
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    episodes = episodes[:n_episodes]
    n = len(episodes)

    fig, ax = plt.subplots(figsize=figsize)

    y_positions = np.arange(n)

    for i, ep in enumerate(episodes):
        y = y_positions[i]

        # Pre-evidence action
        pre_color = "#3498db" if ep.get("pre_evidence_optimal", False) else "#e74c3c"
        ax.scatter([0], [y], c=[pre_color], s=100, marker="o", zorder=3)
        pre_action = ep.get("pre_evidence_action", "?")
        ax.text(0, y + 0.25, pre_action, ha="center", fontsize=8)

        # Post-evidence action
        post_correct = ep.get("replan_correct", False)
        post_color = "#2ecc71" if post_correct else "#e74c3c"
        ax.scatter([2], [y], c=[post_color], s=100, marker="s", zorder=3)
        post_action = ep.get("post_evidence_action", "?")
        ax.text(2, y + 0.25, post_action, ha="center", fontsize=8)

        # Connection line
        replan = ep.get("replan_occurred", False)
        linestyle = "--" if replan else "-"
        linecolor = "#9b59b6" if replan else "#95a5a6"
        ax.plot([0, 2], [y, y], linestyle, color=linecolor, linewidth=2, zorder=2)

        # Episode label
        ep_id = ep.get("episode_id", f"ep_{i}")
        blocked = "Top" if ep.get("blocked_corridor") == 0 else "Bottom"
        ax.text(-0.5, y, f"{ep_id}\n({blocked} blocked)", ha="right", va="center", fontsize=8)

    # Labels
    ax.set_xlim(-1.5, 3)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([0, 2])
    ax.set_xticklabels(["Pre-Evidence", "Post-Evidence"])
    ax.set_yticks([])

    # Legend
    legend_elements = [
        mpatches.Patch(color="#2ecc71", label="Correct"),
        mpatches.Patch(color="#e74c3c", label="Incorrect"),
        plt.Line2D([0], [0], linestyle="--", color="#9b59b6", label="Replan"),
        plt.Line2D([0], [0], linestyle="-", color="#95a5a6", label="No Replan"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")

    ax.set_title("Episode Timeline")
    ax.invert_yaxis()

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_belief_entropy_change(
    episodes: list[dict],
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Any:
    """Plot change in belief entropy before/after evidence.

    Args:
        episodes: List of episode dicts
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    fig, ax = plt.subplots(figsize=figsize)

    pre_entropies = [ep.get("pre_evidence_belief_entropy", 0) for ep in episodes]
    post_entropies = [ep.get("post_evidence_belief_entropy", 0) for ep in episodes]

    ax.scatter(pre_entropies, post_entropies, alpha=0.6, s=30)

    # Add diagonal
    max_val = max(max(pre_entropies, default=1), max(post_entropies, default=1))
    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.5, label="No change")

    ax.set_xlabel("Pre-Evidence Entropy")
    ax.set_ylabel("Post-Evidence Entropy")
    ax.set_title("Belief Entropy: Before vs After Evidence")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add regression line
    if len(pre_entropies) > 1:
        z = np.polyfit(pre_entropies, post_entropies, 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, max_val, 100)
        ax.plot(x_line, p(x_line), "r-", alpha=0.7, label=f"Fit (slope={z[0]:.2f})")

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


if __name__ == "__main__":
    print("Testing replan path plotting...")

    if not HAS_MATPLOTLIB:
        print("matplotlib not available, cannot run tests")
    else:
        # Create dummy data
        result_dict = {
            "n_episodes": 100,
            "replan_rate": 0.72,
            "correct_replan_rate": 0.85,
            "mean_path_efficiency": 0.91,
            "mean_belief_update": 0.0523,
            "per_blocked_corridor": {
                0: {"n": 52, "replan_rate": 0.75, "correct_rate": 0.88},
                1: {"n": 48, "replan_rate": 0.69, "correct_rate": 0.82},
            },
        }

        episodes = [
            {
                "episode_id": f"ep_{i:04d}",
                "blocked_corridor": i % 2,
                "pre_evidence_action": np.random.choice(["UP", "DOWN", "RIGHT"]),
                "post_evidence_action": np.random.choice(["UP", "DOWN", "RIGHT"]),
                "pre_evidence_optimal": np.random.random() > 0.3,
                "replan_occurred": np.random.random() > 0.4,
                "replan_correct": np.random.random() > 0.2,
                "pre_evidence_belief_entropy": np.random.uniform(0.5, 1.5),
                "post_evidence_belief_entropy": np.random.uniform(0.3, 1.2),
            }
            for i in range(20)
        ]

        # Test summary plot
        fig = plot_replan_summary(result_dict)
        if fig:
            plt.show()
            print("Summary plot generated successfully")

        # Test corridor breakdown
        fig = plot_corridor_breakdown(result_dict)
        if fig:
            plt.show()
            print("Corridor breakdown generated successfully")

        # Test timeline
        fig = plot_episode_timeline(episodes)
        if fig:
            plt.show()
            print("Timeline generated successfully")
