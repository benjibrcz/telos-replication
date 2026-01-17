"""
Plotting functions for Experiment 2: Token ablation results.

Generates:
- Layer x position heatmaps for map decoding accuracy
- Layer x position heatmaps for belief-optimality
- Comparison plots showing best positions
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_ablation_heatmap(
    df: pd.DataFrame,
    metric: str = "cell_accuracy",
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "YlOrRd",
) -> Any:
    """Plot heatmap of ablation results.

    Args:
        df: DataFrame with columns [layer, token_position, <metric>]
        metric: Metric to visualize
        output_path: Optional path to save figure
        figsize: Figure size
        cmap: Colormap name

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    # Pivot to create heatmap data
    pivot = df.pivot(index="layer", columns="token_position", values=metric)

    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    im = ax.imshow(pivot.values, cmap=cmap, aspect="auto")

    # Set ticks
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    ax.set_xlabel("Token Position")
    ax.set_ylabel("Layer")
    ax.set_title(f"Ablation Heatmap: {metric}")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(metric)

    # Add value annotations
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            text_color = "white" if val > (pivot.values.max() + pivot.values.min()) / 2 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    # Mark best cell
    best_idx = np.unravel_index(np.argmax(pivot.values), pivot.values.shape)
    rect = plt.Rectangle(
        (best_idx[1] - 0.5, best_idx[0] - 0.5), 1, 1,
        fill=False, edgecolor="green", linewidth=3
    )
    ax.add_patch(rect)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_layer_position_comparison(
    df: pd.DataFrame,
    metrics: list[str] | None = None,
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (12, 8),
) -> Any:
    """Plot comparison of multiple metrics across layers and positions.

    Args:
        df: DataFrame with ablation results
        metrics: List of metrics to compare (default: cell_accuracy, belief_opt_accuracy)
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    if metrics is None:
        metrics = ["cell_accuracy", "belief_opt_accuracy"]

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)

    if n_metrics == 1:
        axes = [axes]

    cmaps = ["YlOrRd", "YlGnBu", "PuRd", "YlGn"]

    for i, metric in enumerate(metrics):
        ax = axes[i]

        pivot = df.pivot(index="layer", columns="token_position", values=metric)

        im = ax.imshow(pivot.values, cmap=cmaps[i % len(cmaps)], aspect="auto")

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)

        ax.set_xlabel("Token Position")
        ax.set_ylabel("Layer")
        ax.set_title(metric.replace("_", " ").title())

        plt.colorbar(im, ax=ax)

        # Mark best
        best_idx = np.unravel_index(np.argmax(pivot.values), pivot.values.shape)
        rect = plt.Rectangle(
            (best_idx[1] - 0.5, best_idx[0] - 0.5), 1, 1,
            fill=False, edgecolor="green", linewidth=2
        )
        ax.add_patch(rect)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_layer_profile(
    df: pd.DataFrame,
    metric: str = "cell_accuracy",
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (10, 6),
) -> Any:
    """Plot metric as a function of layer for each position.

    Args:
        df: DataFrame with ablation results
        metric: Metric to plot
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    fig, ax = plt.subplots(figsize=figsize)

    positions = df["token_position"].unique()
    colors = plt.cm.Set2(np.linspace(0, 1, len(positions)))

    for pos, color in zip(positions, colors):
        pos_df = df[df["token_position"] == pos].sort_values("layer")
        ax.plot(pos_df["layer"], pos_df[metric], "o-", label=pos, color=color, linewidth=2, markersize=6)

    ax.set_xlabel("Layer")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"{metric.replace('_', ' ').title()} vs Layer")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


def plot_position_profile(
    df: pd.DataFrame,
    metric: str = "cell_accuracy",
    selected_layers: list[int] | None = None,
    output_path: Path | str | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Any:
    """Plot metric as a function of position for selected layers.

    Args:
        df: DataFrame with ablation results
        metric: Metric to plot
        selected_layers: Layers to include (default: early, middle, late)
        output_path: Optional path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plot")
        return None

    if selected_layers is None:
        layers = sorted(df["layer"].unique())
        # Select early, middle, late
        if len(layers) >= 3:
            selected_layers = [layers[0], layers[len(layers) // 2], layers[-1]]
        else:
            selected_layers = layers

    fig, ax = plt.subplots(figsize=figsize)

    positions = df["token_position"].unique()
    x = np.arange(len(positions))
    width = 0.8 / len(selected_layers)

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(selected_layers)))

    for i, layer in enumerate(selected_layers):
        layer_df = df[df["layer"] == layer]
        values = [layer_df[layer_df["token_position"] == pos][metric].values[0]
                 if pos in layer_df["token_position"].values else 0
                 for pos in positions]

        offset = (i - len(selected_layers) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=f"Layer {layer}", color=colors[i])

    ax.set_xticks(x)
    ax.set_xticklabels(positions, rotation=45, ha="right")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"{metric.replace('_', ' ').title()} by Position and Layer")
    ax.legend()
    ax.set_ylim(0, 1)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {output_path}")

    return fig


if __name__ == "__main__":
    print("Testing ablation heatmap plotting...")

    if not HAS_MATPLOTLIB:
        print("matplotlib not available, cannot run tests")
    else:
        # Create dummy data
        layers = [0, 4, 8, 12, 16, 20, 24]
        positions = ["last_map_token", "last_prompt_token", "pre_action_token"]

        data = []
        for layer in layers:
            for pos in positions:
                # Simulate pattern: accuracy increases with layer, varies by position
                base = 0.3 + 0.4 * (layer / max(layers))
                pos_offset = {"last_map_token": 0.1, "last_prompt_token": 0.05, "pre_action_token": 0}[pos]
                noise = np.random.uniform(-0.05, 0.05)
                data.append({
                    "layer": layer,
                    "token_position": pos,
                    "cell_accuracy": min(0.95, base + pos_offset + noise),
                    "belief_opt_accuracy": min(0.95, base + pos_offset + 0.05 + noise),
                })

        df = pd.DataFrame(data)

        # Test heatmap
        fig = plot_ablation_heatmap(df, metric="cell_accuracy")
        if fig:
            plt.show()
            print("Heatmap generated successfully")

        # Test comparison
        fig = plot_layer_position_comparison(df)
        if fig:
            plt.show()
            print("Comparison plot generated successfully")

        # Test layer profile
        fig = plot_layer_profile(df)
        if fig:
            plt.show()
            print("Layer profile generated successfully")
