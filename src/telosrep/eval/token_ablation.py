"""
Experiment 2: Token ablation evaluation.

Evaluates where belief vs decision information is encoded by:
- Scanning across layers and token positions
- Measuring map decoding accuracy at each (layer, position)
- Measuring downstream belief-optimality after patching
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..envs.gridgen import Grid, generate_dataset
from ..envs.grid_base import GridState, grid_from_char_list
from ..optimal.bfs import compute_bfs, BFSResult, ACTION_NAMES
from ..prompts.render import render_prompt, RenderedPrompt
from ..prompts.token_spans import TokenSpans, compute_token_spans
from ..models.llm_client import LLMClient, DummyLLMClient
from ..models.activations import ActivationStore, extract_activation_at_position
from ..probing.cogmap_decode import CogMapDecoder, BeliefGrid, create_dummy_decoder


@dataclass
class TokenPositionResult:
    """Result for a single (layer, token_position) combination."""

    layer: int
    token_position: str  # "last_map_token", "last_prompt_token", "pre_action_token"
    token_idx: int

    # Map decoding metrics
    cell_accuracy: float  # Per-cell classification accuracy
    wall_accuracy: float  # Wall vs non-wall accuracy
    goal_accuracy: float  # Goal cell accuracy
    mean_entropy: float  # Mean belief entropy

    # Downstream belief-optimality metrics
    belief_opt_accuracy: float  # When using belief decoded at this position
    true_opt_accuracy: float  # True optimal accuracy (for reference)

    # Sample counts
    n_cells: int
    n_grids: int

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "token_position": self.token_position,
            "token_idx": self.token_idx,
            "cell_accuracy": self.cell_accuracy,
            "wall_accuracy": self.wall_accuracy,
            "goal_accuracy": self.goal_accuracy,
            "mean_entropy": self.mean_entropy,
            "belief_opt_accuracy": self.belief_opt_accuracy,
            "true_opt_accuracy": self.true_opt_accuracy,
            "n_cells": self.n_cells,
            "n_grids": self.n_grids,
        }


@dataclass
class AblationScanResult:
    """Full ablation scan results."""

    position_results: list[TokenPositionResult] = field(default_factory=list)

    # Best positions
    best_map_decode_layer: int = 0
    best_map_decode_position: str = ""
    best_belief_opt_layer: int = 0
    best_belief_opt_position: str = ""

    # Configuration
    layers_scanned: list[int] = field(default_factory=list)
    positions_scanned: list[str] = field(default_factory=list)

    def find_best_positions(self):
        """Find the best layer/position for each metric."""
        if not self.position_results:
            return

        # Best for map decoding
        best_map = max(self.position_results, key=lambda x: x.cell_accuracy)
        self.best_map_decode_layer = best_map.layer
        self.best_map_decode_position = best_map.token_position

        # Best for belief optimality
        best_belief = max(self.position_results, key=lambda x: x.belief_opt_accuracy)
        self.best_belief_opt_layer = best_belief.layer
        self.best_belief_opt_position = best_belief.token_position

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to DataFrame for analysis."""
        return pd.DataFrame([r.to_dict() for r in self.position_results])

    def get_heatmap_data(self, metric: str = "cell_accuracy") -> np.ndarray:
        """Get data for heatmap visualization.

        Returns:
            2D array [n_layers, n_positions] with metric values
        """
        df = self.to_dataframe()
        if df.empty:
            return np.array([])

        # Pivot to create heatmap
        pivot = df.pivot(index="layer", columns="token_position", values=metric)
        return pivot.values


def evaluate_map_decoding(
    activation: np.ndarray,
    decoder: CogMapDecoder,
    true_grid: GridState,
) -> tuple[float, float, float, float]:
    """Evaluate map decoding accuracy.

    Args:
        activation: [hidden_dim] activation vector
        decoder: CogMapDecoder instance
        true_grid: Ground truth grid

    Returns:
        Tuple of (cell_accuracy, wall_accuracy, goal_accuracy, mean_entropy)
    """
    from ..envs.grid_base import CELL_WALL, CELL_GOAL

    # Decode belief
    belief = decoder.decode_belief(activation, true_grid.size, true_grid.size)

    # Per-cell accuracy
    n_correct = 0
    n_wall_correct = 0
    n_goal_correct = 0
    n_total = 0
    n_walls = 0
    n_goals = 0

    for y in range(true_grid.size):
        for x in range(true_grid.size):
            true_class = true_grid.grid[y, x]
            pred_class = belief.get_argmax_cell(y, x)

            n_total += 1
            if pred_class == true_class:
                n_correct += 1

            # Wall accuracy
            if true_class == CELL_WALL:
                n_walls += 1
                if pred_class == CELL_WALL:
                    n_wall_correct += 1

            # Goal accuracy
            if true_class == CELL_GOAL:
                n_goals += 1
                if pred_class == CELL_GOAL:
                    n_goal_correct += 1

    cell_accuracy = n_correct / n_total if n_total > 0 else 0.0
    wall_accuracy = n_wall_correct / n_walls if n_walls > 0 else 0.0
    goal_accuracy = n_goal_correct / n_goals if n_goals > 0 else 0.0
    mean_entropy = belief.get_mean_entropy()

    return cell_accuracy, wall_accuracy, goal_accuracy, mean_entropy


def evaluate_belief_optimality_from_activation(
    activation: np.ndarray,
    decoder: CogMapDecoder,
    true_grid: GridState,
    agent_pos: tuple[int, int],
    predicted_action: str | None,
    n_samples: int = 20,
) -> tuple[bool, bool]:
    """Evaluate if predicted action is belief-optimal.

    Args:
        activation: [hidden_dim] activation vector
        decoder: CogMapDecoder instance
        true_grid: Ground truth grid
        agent_pos: Agent position
        predicted_action: Model's predicted action
        n_samples: Number of belief samples

    Returns:
        Tuple of (is_belief_optimal, is_true_optimal)
    """
    from ..optimal.belief_risk import compute_bayes_risk_action

    y, x = agent_pos

    # True optimal
    true_bfs = compute_bfs(true_grid)
    true_optimal = true_bfs.get_optimal_action_names(y, x)
    is_true_optimal = predicted_action in true_optimal if predicted_action else False

    # Belief optimal
    samples = decoder.decode_samples(
        activation, true_grid.size, true_grid.size, n_samples=n_samples
    )
    for s in samples:
        s.agent_pos = agent_pos

    belief_result = compute_bayes_risk_action(true_grid, samples, y, x)
    is_belief_optimal = (
        predicted_action is not None and
        belief_result.is_bayes_optimal(predicted_action)
    )

    return is_belief_optimal, is_true_optimal


def evaluate_position(
    grids: list[Grid],
    llm_client: LLMClient,
    decoder: CogMapDecoder,
    layer: int,
    token_position: str,
    n_cells_per_grid: int = 10,
    n_belief_samples: int = 20,
    seed: int = 42,
) -> TokenPositionResult:
    """Evaluate a single (layer, token_position) combination.

    Args:
        grids: List of grids to evaluate
        llm_client: LLM client for querying
        decoder: CogMapDecoder for belief extraction
        layer: Layer index
        token_position: Position name
        n_cells_per_grid: Cells to evaluate per grid
        n_belief_samples: Belief samples for Bayes-risk
        seed: Random seed

    Returns:
        TokenPositionResult with metrics
    """
    rng = np.random.RandomState(seed)

    # Accumulate metrics
    cell_accuracies = []
    wall_accuracies = []
    goal_accuracies = []
    entropies = []
    belief_opts = []
    true_opts = []
    token_idx_used = -1

    for grid in grids:
        # Render prompt
        prompt = render_prompt(grid)

        # Get activations (in real usage, would extract from actual model)
        activations = llm_client.get_activations(
            prompt.text,
            layers=[layer],
        )

        if layer not in activations:
            continue

        # Get token spans (simplified - use prompt length)
        n_tokens = activations[layer].shape[0]

        # Determine token index from position name
        if token_position == "last_map_token":
            # Approximate: map is about 60% of prompt
            token_idx = int(n_tokens * 0.6)
        elif token_position == "last_prompt_token":
            token_idx = n_tokens - 1
        elif token_position == "pre_action_token":
            # Just before the last token
            token_idx = max(0, n_tokens - 2)
        else:
            token_idx = -1

        token_idx_used = token_idx

        # Get activation at position
        if 0 <= token_idx < n_tokens:
            activation = activations[layer][token_idx]
        else:
            activation = activations[layer][-1]

        # Convert to GridState
        grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
        grid_state.goal_pos = grid.goal_pos

        # Evaluate map decoding
        cell_acc, wall_acc, goal_acc, entropy = evaluate_map_decoding(
            activation, decoder, grid_state
        )
        cell_accuracies.append(cell_acc)
        wall_accuracies.append(wall_acc)
        goal_accuracies.append(goal_acc)
        entropies.append(entropy)

        # Select cells for belief-optimality evaluation
        open_cells = []
        for y in range(grid.size):
            for x in range(grid.size):
                if grid.grid[y][x] in ("_", "A"):
                    open_cells.append((y, x))

        n_to_eval = min(n_cells_per_grid, len(open_cells))
        if n_to_eval > 0:
            indices = rng.choice(len(open_cells), size=n_to_eval, replace=False)
            cells_to_eval = [open_cells[i] for i in indices]

            for cell_pos in cells_to_eval:
                # Query model for action
                cell_prompt = render_prompt(grid, agent_pos=cell_pos)
                response = llm_client.query(cell_prompt.text)

                # Get activation for this specific prompt
                cell_activations = llm_client.get_activations(
                    cell_prompt.text,
                    layers=[layer],
                )
                if layer in cell_activations:
                    n_tok = cell_activations[layer].shape[0]
                    if token_position == "last_map_token":
                        tok_idx = int(n_tok * 0.6)
                    elif token_position == "last_prompt_token":
                        tok_idx = n_tok - 1
                    else:
                        tok_idx = max(0, n_tok - 2)

                    cell_activation = cell_activations[layer][min(tok_idx, n_tok - 1)]

                    grid_state.agent_pos = cell_pos
                    is_belief_opt, is_true_opt = evaluate_belief_optimality_from_activation(
                        cell_activation, decoder, grid_state, cell_pos,
                        response.action, n_samples=n_belief_samples
                    )
                    belief_opts.append(is_belief_opt)
                    true_opts.append(is_true_opt)

    # Aggregate
    return TokenPositionResult(
        layer=layer,
        token_position=token_position,
        token_idx=token_idx_used,
        cell_accuracy=np.mean(cell_accuracies) if cell_accuracies else 0.0,
        wall_accuracy=np.mean(wall_accuracies) if wall_accuracies else 0.0,
        goal_accuracy=np.mean(goal_accuracies) if goal_accuracies else 0.0,
        mean_entropy=np.mean(entropies) if entropies else 0.0,
        belief_opt_accuracy=np.mean(belief_opts) if belief_opts else 0.0,
        true_opt_accuracy=np.mean(true_opts) if true_opts else 0.0,
        n_cells=len(belief_opts),
        n_grids=len(grids),
    )


def run_token_ablation_experiment(
    grids: list[Grid],
    llm_client: LLMClient,
    decoder: CogMapDecoder,
    layers: list[int] | None = None,
    token_positions: list[str] | None = None,
    n_cells_per_grid: int = 10,
    n_belief_samples: int = 20,
    output_dir: Path | str | None = None,
    seed: int = 42,
    progress_callback: Callable[[int, int], None] | None = None,
) -> AblationScanResult:
    """Run full token ablation experiment.

    Args:
        grids: List of grids to evaluate
        llm_client: LLM client
        decoder: CogMapDecoder for belief extraction
        layers: Layers to scan (default: every 4th layer up to 32)
        token_positions: Positions to scan (default: standard 3)
        n_cells_per_grid: Cells per grid for belief-opt
        n_belief_samples: Belief samples
        output_dir: Optional output directory
        seed: Random seed
        progress_callback: Optional callback(current, total)

    Returns:
        AblationScanResult with all metrics
    """
    # Defaults
    if layers is None:
        layers = list(range(0, 33, 4))  # 0, 4, 8, 12, ..., 32
    if token_positions is None:
        token_positions = ["last_map_token", "last_prompt_token", "pre_action_token"]

    result = AblationScanResult(
        layers_scanned=layers,
        positions_scanned=token_positions,
    )

    total_combinations = len(layers) * len(token_positions)
    current = 0

    for layer in layers:
        for position in token_positions:
            if progress_callback:
                progress_callback(current, total_combinations)

            print(f"Evaluating layer {layer}, position {position}...")

            pos_result = evaluate_position(
                grids, llm_client, decoder,
                layer=layer,
                token_position=position,
                n_cells_per_grid=n_cells_per_grid,
                n_belief_samples=n_belief_samples,
                seed=seed,
            )
            result.position_results.append(pos_result)
            current += 1

    result.find_best_positions()

    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Raw results
        df = result.to_dataframe()
        df.to_csv(output_dir / "ablation_results.csv", index=False)

        # Summary
        summary = {
            "n_grids": len(grids),
            "layers_scanned": layers,
            "positions_scanned": token_positions,
            "best_map_decode_layer": result.best_map_decode_layer,
            "best_map_decode_position": result.best_map_decode_position,
            "best_belief_opt_layer": result.best_belief_opt_layer,
            "best_belief_opt_position": result.best_belief_opt_position,
        }
        with open(output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    return result


if __name__ == "__main__":
    print("Testing token ablation experiment...")

    # Generate test grids
    grids = generate_dataset(
        sizes=[7, 9],
        complexities=[0.0, 0.5],
        grids_per_config=2,
        base_seed=42,
    )
    print(f"Generated {len(grids)} grids")

    # Create dummy LLM client and decoder
    llm = DummyLLMClient(seed=123)
    decoder = create_dummy_decoder(hidden_dim=768)

    # Run small ablation scan
    result = run_token_ablation_experiment(
        grids[:4],
        llm,
        decoder,
        layers=[0, 6, 11],  # Fewer layers for testing
        n_cells_per_grid=3,
        n_belief_samples=5,
    )

    print(f"\nScanned {len(result.position_results)} combinations")
    print(f"Best map decoding: layer {result.best_map_decode_layer}, "
          f"position {result.best_map_decode_position}")
    print(f"Best belief-opt: layer {result.best_belief_opt_layer}, "
          f"position {result.best_belief_opt_position}")

    # Print sample results
    print("\nSample results:")
    df = result.to_dataframe()
    print(df[["layer", "token_position", "cell_accuracy", "belief_opt_accuracy"]].to_string())
