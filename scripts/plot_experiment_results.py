#!/usr/bin/env python
"""
Generate publication-quality figures from behavioral experiment results.
"""

import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict


def load_results(results_dir="outputs/experiments"):
    """Load the most recent results file."""
    results_dir = Path(results_dir)
    files = sorted(results_dir.glob("behavioral_results_*.json"))
    if not files:
        raise FileNotFoundError(f"No results files found in {results_dir}")

    # Load all files and merge
    all_results = {"scaling": [], "belief": [], "consistency": []}
    for f in files:
        with open(f) as fp:
            data = json.load(fp)
            for key in all_results:
                if key in data:
                    all_results[key].extend(data[key])

    return all_results


def plot_accuracy_by_complexity(results, output_dir):
    """Plot accuracy vs grid complexity."""
    fig, ax = plt.subplots(figsize=(8, 5))

    by_complexity = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        c = r["complexity"]
        by_complexity[c]["total"] += 1
        if r["is_correct"]:
            by_complexity[c]["correct"] += 1

    complexities = sorted(by_complexity.keys())
    accuracies = [by_complexity[c]["correct"] / by_complexity[c]["total"] * 100
                  for c in complexities]
    counts = [by_complexity[c]["total"] for c in complexities]

    bars = ax.bar(range(len(complexities)), accuracies, color='steelblue', edgecolor='black')

    # Add value labels on bars
    for i, (acc, count) in enumerate(zip(accuracies, counts)):
        ax.text(i, acc + 2, f'{acc:.0f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.text(i, acc/2, f'n={count}', ha='center', va='center', fontsize=9, color='white')

    ax.set_xticks(range(len(complexities)))
    ax.set_xticklabels([f'{c:.1f}' for c in complexities])
    ax.set_xlabel('Grid Complexity', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Model Accuracy vs Grid Complexity', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    ax.legend(loc='lower left')

    plt.tight_layout()
    out_path = output_dir / "accuracy_by_complexity.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def plot_accuracy_by_distance(results, output_dir):
    """Plot accuracy vs distance to goal."""
    fig, ax = plt.subplots(figsize=(10, 5))

    by_distance = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        d = r["distance"]
        by_distance[d]["total"] += 1
        if r["is_correct"]:
            by_distance[d]["correct"] += 1

    distances = sorted(by_distance.keys())
    accuracies = [by_distance[d]["correct"] / by_distance[d]["total"] * 100
                  for d in distances]
    counts = [by_distance[d]["total"] for d in distances]

    # Color bars by accuracy
    colors = ['#2ecc71' if acc >= 70 else '#f39c12' if acc >= 50 else '#e74c3c'
              for acc in accuracies]

    bars = ax.bar(distances, accuracies, color=colors, edgecolor='black')

    # Add count labels
    for d, acc, count in zip(distances, accuracies, counts):
        ax.text(d, acc + 2, f'{acc:.0f}%', ha='center', va='bottom', fontsize=9)
        ax.text(d, 5, f'n={count}', ha='center', va='bottom', fontsize=8, color='gray')

    ax.set_xlabel('Distance to Goal (steps)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Model Accuracy vs Distance to Goal', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#2ecc71', edgecolor='black', label='>=70%'),
        mpatches.Patch(facecolor='#f39c12', edgecolor='black', label='50-70%'),
        mpatches.Patch(facecolor='#e74c3c', edgecolor='black', label='<50%'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', title='Accuracy')

    plt.tight_layout()
    out_path = output_dir / "accuracy_by_distance.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def plot_size_complexity_heatmap(results, output_dir):
    """Plot accuracy heatmap: grid size vs complexity."""
    fig, ax = plt.subplots(figsize=(8, 6))

    by_size_complexity = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        key = (r["size"], r["complexity"])
        by_size_complexity[key]["total"] += 1
        if r["is_correct"]:
            by_size_complexity[key]["correct"] += 1

    sizes = sorted(set(r["size"] for r in results))
    complexities = sorted(set(r["complexity"] for r in results))

    # Create matrix
    matrix = np.zeros((len(sizes), len(complexities)))
    for i, size in enumerate(sizes):
        for j, comp in enumerate(complexities):
            stats = by_size_complexity[(size, comp)]
            if stats["total"] > 0:
                matrix[i, j] = stats["correct"] / stats["total"] * 100
            else:
                matrix[i, j] = np.nan

    im = ax.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')

    # Add text annotations
    for i in range(len(sizes)):
        for j in range(len(complexities)):
            val = matrix[i, j]
            if not np.isnan(val):
                color = 'white' if val < 50 else 'black'
                ax.text(j, i, f'{val:.0f}%', ha='center', va='center',
                       fontsize=12, fontweight='bold', color=color)

    ax.set_xticks(range(len(complexities)))
    ax.set_xticklabels([f'{c:.1f}' for c in complexities])
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([f'{s}x{s}' for s in sizes])
    ax.set_xlabel('Grid Complexity', fontsize=12)
    ax.set_ylabel('Grid Size', fontsize=12)
    ax.set_title('Accuracy by Grid Size and Complexity', fontsize=14, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Accuracy (%)', fontsize=11)

    plt.tight_layout()
    out_path = output_dir / "size_complexity_heatmap.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def plot_error_breakdown(results, output_dir):
    """Plot pie chart of error types from belief analysis."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Count error types
    error_types = defaultdict(int)
    belief_explained = 0
    belief_not_explained = 0

    for r in results:
        if not r["is_correct"]:
            error_type = r.get("error_type", "unknown")
            error_types[error_type] += 1
            if r.get("belief_explained"):
                belief_explained += 1
            elif error_type == "wall_collision":
                belief_not_explained += 1

    # Plot 1: Error types
    if error_types:
        labels = []
        sizes = []
        colors = []
        color_map = {
            "wall_collision": "#e74c3c",
            "suboptimal": "#f39c12",
            "moving_away": "#9b59b6",
            "longer_path": "#3498db",
            "unknown": "#95a5a6",
        }
        label_map = {
            "wall_collision": "Wall Collision",
            "suboptimal": "Suboptimal Move",
            "moving_away": "Moving Away",
            "longer_path": "Longer Path",
            "unknown": "Unknown",
        }

        for error_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
            labels.append(f"{label_map.get(error_type, error_type)}\n({count})")
            sizes.append(count)
            colors.append(color_map.get(error_type, "#95a5a6"))

        wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=colors,
                                            autopct='%1.0f%%', startangle=90,
                                            textprops={'fontsize': 10})
        ax1.set_title('Error Type Breakdown', fontsize=14, fontweight='bold')
    else:
        ax1.text(0.5, 0.5, 'No errors', ha='center', va='center', fontsize=14)
        ax1.set_title('Error Type Breakdown', fontsize=14, fontweight='bold')

    # Plot 2: Belief-explained errors (for wall collisions only)
    wall_total = error_types.get("wall_collision", 0)
    if wall_total > 0:
        sizes2 = [belief_explained, belief_not_explained]
        labels2 = [f'Belief-Explained\n({belief_explained})',
                   f'Not Explained\n({belief_not_explained})']
        colors2 = ['#27ae60', '#c0392b']

        wedges, texts, autotexts = ax2.pie(sizes2, labels=labels2, colors=colors2,
                                            autopct='%1.0f%%', startangle=90,
                                            textprops={'fontsize': 10})
        ax2.set_title('Wall Collisions: Belief Analysis', fontsize=14, fontweight='bold')
    else:
        ax2.text(0.5, 0.5, 'No wall collisions', ha='center', va='center', fontsize=14)
        ax2.set_title('Wall Collisions: Belief Analysis', fontsize=14, fontweight='bold')

    plt.tight_layout()
    out_path = output_dir / "error_breakdown.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def plot_summary_dashboard(scaling_results, belief_results, output_dir):
    """Create a summary dashboard with key metrics."""
    fig = plt.figure(figsize=(14, 10))

    # Overall stats
    total_scaling = len(scaling_results)
    correct_scaling = sum(r["is_correct"] for r in scaling_results)
    overall_acc = correct_scaling / total_scaling * 100 if total_scaling > 0 else 0

    # Create grid
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Top banner - key metrics
    ax_banner = fig.add_subplot(gs[0, :])
    ax_banner.axis('off')

    # Key metrics text
    metrics_text = f"""
    GRID NAVIGATION BEHAVIORAL ANALYSIS

    Total Evaluations: {total_scaling}    |    Overall Accuracy: {overall_acc:.1f}%    |    Model: Llama-3.3-70B-Instruct
    """
    ax_banner.text(0.5, 0.5, metrics_text, ha='center', va='center', fontsize=14,
                   fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    # Accuracy by complexity (bottom left)
    ax1 = fig.add_subplot(gs[1, 0])
    by_complexity = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in scaling_results:
        c = r["complexity"]
        by_complexity[c]["total"] += 1
        if r["is_correct"]:
            by_complexity[c]["correct"] += 1

    complexities = sorted(by_complexity.keys())
    accuracies = [by_complexity[c]["correct"] / by_complexity[c]["total"] * 100
                  for c in complexities]

    ax1.bar(range(len(complexities)), accuracies, color='steelblue', edgecolor='black')
    ax1.set_xticks(range(len(complexities)))
    ax1.set_xticklabels([f'{c:.1f}' for c in complexities])
    ax1.set_xlabel('Complexity')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Accuracy by Complexity', fontweight='bold')
    ax1.set_ylim(0, 110)
    ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.5)

    # Accuracy by distance (bottom middle)
    ax2 = fig.add_subplot(gs[1, 1])
    by_distance = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in scaling_results:
        d = r["distance"]
        by_distance[d]["total"] += 1
        if r["is_correct"]:
            by_distance[d]["correct"] += 1

    distances = sorted(by_distance.keys())
    accuracies_d = [by_distance[d]["correct"] / by_distance[d]["total"] * 100
                    for d in distances]

    ax2.plot(distances, accuracies_d, 'o-', color='steelblue', linewidth=2, markersize=8)
    ax2.set_xlabel('Distance to Goal')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy by Distance', fontweight='bold')
    ax2.set_ylim(0, 110)
    ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5)

    # Error breakdown (bottom right)
    ax3 = fig.add_subplot(gs[1, 2])
    if belief_results:
        n_correct = sum(r["is_correct"] for r in belief_results)
        n_wall = sum(1 for r in belief_results if r.get("error_type") == "wall_collision")
        n_other = len(belief_results) - n_correct - n_wall

        sizes = [n_correct, n_wall, n_other]
        labels = [f'Correct\n({n_correct})', f'Wall Collision\n({n_wall})', f'Other Error\n({n_other})']
        colors = ['#27ae60', '#e74c3c', '#f39c12']

        ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.0f%%', startangle=90)
        ax3.set_title('Response Breakdown', fontweight='bold')

    # Heatmap (bottom row, spanning all columns)
    ax4 = fig.add_subplot(gs[2, :])
    by_size_complexity = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in scaling_results:
        key = (r["size"], r["complexity"])
        by_size_complexity[key]["total"] += 1
        if r["is_correct"]:
            by_size_complexity[key]["correct"] += 1

    sizes = sorted(set(r["size"] for r in scaling_results))
    complexities = sorted(set(r["complexity"] for r in scaling_results))

    matrix = np.zeros((len(sizes), len(complexities)))
    for i, size in enumerate(sizes):
        for j, comp in enumerate(complexities):
            stats = by_size_complexity[(size, comp)]
            if stats["total"] > 0:
                matrix[i, j] = stats["correct"] / stats["total"] * 100

    im = ax4.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')

    for i in range(len(sizes)):
        for j in range(len(complexities)):
            val = matrix[i, j]
            color = 'white' if val < 50 else 'black'
            ax4.text(j, i, f'{val:.0f}%', ha='center', va='center',
                    fontsize=11, fontweight='bold', color=color)

    ax4.set_xticks(range(len(complexities)))
    ax4.set_xticklabels([f'c={c:.1f}' for c in complexities])
    ax4.set_yticks(range(len(sizes)))
    ax4.set_yticklabels([f'{s}x{s}' for s in sizes])
    ax4.set_xlabel('Grid Complexity')
    ax4.set_ylabel('Grid Size')
    ax4.set_title('Accuracy Matrix: Size x Complexity', fontweight='bold')

    cbar = plt.colorbar(im, ax=ax4, orientation='vertical', shrink=0.8)
    cbar.set_label('Accuracy (%)')

    plt.tight_layout()
    out_path = output_dir / "summary_dashboard.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="outputs/experiments")
    parser.add_argument("--output-dir", "-o", default="outputs/figures/experiments")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading results...")
    results = load_results(args.results_dir)

    scaling_results = results.get("scaling", [])
    belief_results = results.get("belief", [])

    print(f"Loaded {len(scaling_results)} scaling results, {len(belief_results)} belief results")

    if scaling_results:
        print("\nGenerating scaling experiment figures...")
        plot_accuracy_by_complexity(scaling_results, output_dir)
        plot_accuracy_by_distance(scaling_results, output_dir)
        plot_size_complexity_heatmap(scaling_results, output_dir)

    if belief_results:
        print("\nGenerating belief analysis figures...")
        plot_error_breakdown(belief_results, output_dir)

    if scaling_results or belief_results:
        print("\nGenerating summary dashboard...")
        plot_summary_dashboard(scaling_results, belief_results, output_dir)

    print(f"\nAll figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
