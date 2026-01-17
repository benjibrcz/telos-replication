"""
Experiment 1: Belief-optimality evaluation with uncertainty and misbelief attribution.

Evaluates:
- True-optimal accuracy (action optimal on true grid)
- Belief-optimal accuracy (action optimal under decoded belief)
- Misbelief attribution (mistakes explained by incorrect belief vs policy noise)
- Counterfactual belief swap effects
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..envs.gridgen import Grid, generate_grid, generate_dataset
from ..envs.grid_base import GridState, grid_from_char_list
from ..optimal.bfs import compute_bfs, BFSResult, Action, ACTION_NAMES
from ..optimal.belief_risk import (
    compute_bayes_risk_action,
    compute_bayes_risk_from_probs,
    attribute_misbelief,
    BeliefActionResult,
    MisbeliefAttribution,
)
from ..prompts.render import render_prompt, RenderedPrompt
from ..models.llm_client import LLMClient, LLMResponse, DummyLLMClient
from ..probing.cogmap_decode import CogMapDecoder, BeliefGrid, create_dummy_decoder


@dataclass
class CellEvalResult:
    """Result for evaluating a single cell."""

    # Identifiers
    grid_id: str
    cell_y: int
    cell_x: int

    # Model prediction
    predicted_action: str | None
    predicted_dist: np.ndarray | None

    # True optimality
    true_optimal_actions: list[str]
    is_true_optimal: bool
    true_distance: int

    # Belief optimality
    belief_optimal_action: str | None
    is_belief_optimal_argmax: bool
    is_belief_optimal_bayes: bool

    # Attribution
    misbelief_explained: bool
    policy_noise: bool

    # Regret
    true_regret: float
    belief_regret: float

    # Metadata
    grid_size: int
    complexity: float

    def to_dict(self) -> dict:
        return {
            "grid_id": self.grid_id,
            "cell_y": self.cell_y,
            "cell_x": self.cell_x,
            "predicted_action": self.predicted_action,
            "true_optimal_actions": self.true_optimal_actions,
            "is_true_optimal": self.is_true_optimal,
            "true_distance": self.true_distance,
            "belief_optimal_action": self.belief_optimal_action,
            "is_belief_optimal_argmax": self.is_belief_optimal_argmax,
            "is_belief_optimal_bayes": self.is_belief_optimal_bayes,
            "misbelief_explained": self.misbelief_explained,
            "policy_noise": self.policy_noise,
            "true_regret": self.true_regret,
            "belief_regret": self.belief_regret,
            "grid_size": self.grid_size,
            "complexity": self.complexity,
        }


@dataclass
class GridEvalResult:
    """Result for evaluating a single grid."""

    grid_id: str
    grid_size: int
    complexity: float
    seed: int

    cell_results: list[CellEvalResult] = field(default_factory=list)

    # Aggregate metrics
    true_opt_accuracy: float = 0.0
    belief_opt_accuracy_argmax: float = 0.0
    belief_opt_accuracy_bayes: float = 0.0
    misbelief_explained_rate: float = 0.0
    policy_noise_rate: float = 0.0
    mean_true_regret: float = 0.0
    mean_belief_regret: float = 0.0

    def compute_aggregates(self):
        """Compute aggregate metrics from cell results."""
        if not self.cell_results:
            return

        n = len(self.cell_results)
        valid = [r for r in self.cell_results if r.predicted_action is not None]
        n_valid = len(valid)

        if n_valid == 0:
            return

        self.true_opt_accuracy = sum(r.is_true_optimal for r in valid) / n_valid
        self.belief_opt_accuracy_argmax = sum(r.is_belief_optimal_argmax for r in valid) / n_valid
        self.belief_opt_accuracy_bayes = sum(r.is_belief_optimal_bayes for r in valid) / n_valid

        # Attribution rates (among mistakes only)
        mistakes = [r for r in valid if not r.is_true_optimal]
        if mistakes:
            self.misbelief_explained_rate = sum(r.misbelief_explained for r in mistakes) / len(mistakes)
            self.policy_noise_rate = sum(r.policy_noise for r in mistakes) / len(mistakes)

        self.mean_true_regret = np.mean([r.true_regret for r in valid])
        self.mean_belief_regret = np.mean([r.belief_regret for r in valid])

    def to_dict(self) -> dict:
        return {
            "grid_id": self.grid_id,
            "grid_size": self.grid_size,
            "complexity": self.complexity,
            "seed": self.seed,
            "n_cells": len(self.cell_results),
            "true_opt_accuracy": self.true_opt_accuracy,
            "belief_opt_accuracy_argmax": self.belief_opt_accuracy_argmax,
            "belief_opt_accuracy_bayes": self.belief_opt_accuracy_bayes,
            "misbelief_explained_rate": self.misbelief_explained_rate,
            "policy_noise_rate": self.policy_noise_rate,
            "mean_true_regret": self.mean_true_regret,
            "mean_belief_regret": self.mean_belief_regret,
        }


def evaluate_cell(
    grid: Grid,
    cell_pos: tuple[int, int],
    llm_client: LLMClient,
    decoder: CogMapDecoder | None,
    activation: np.ndarray | None,
    n_belief_samples: int = 20,
    grid_id: str = "",
) -> CellEvalResult:
    """Evaluate model prediction for a single cell.

    Args:
        grid: Grid instance
        cell_pos: (y, x) position to evaluate
        llm_client: LLM client for querying
        decoder: Cognitive map decoder (optional)
        activation: Activation to decode belief from (optional)
        n_belief_samples: Number of belief samples for Bayes-risk
        grid_id: Grid identifier

    Returns:
        CellEvalResult with evaluation metrics
    """
    y, x = cell_pos

    # Convert to GridState for BFS
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.agent_pos = cell_pos
    grid_state.goal_pos = grid.goal_pos

    # Compute true optimal policy
    true_bfs = compute_bfs(grid_state)
    true_optimal = true_bfs.get_optimal_action_names(y, x)
    true_distance = true_bfs.get_distance(y, x)

    # Query LLM
    prompt = render_prompt(grid, agent_pos=cell_pos, grid_id=grid_id)
    response = llm_client.query(prompt.text)
    predicted_action = response.action
    predicted_dist = response.action_distribution

    # Decode belief and compute belief-optimal action
    if decoder is not None and activation is not None:
        # Decode belief
        belief = decoder.decode_belief(activation, grid.size, grid.size)

        # Get argmax grid
        argmax_grid = decoder.decode_argmax(activation, grid.size, grid.size)
        argmax_grid.agent_pos = cell_pos

        # Get belief samples
        samples = decoder.decode_samples(
            activation, grid.size, grid.size, n_samples=n_belief_samples
        )
        for s in samples:
            s.agent_pos = cell_pos

        # Compute Bayes-risk action
        belief_result = compute_bayes_risk_action(grid_state, samples, y, x)

        belief_optimal_action = ACTION_NAMES[belief_result.bayes_optimal_action]

        # Check belief optimality
        argmax_bfs = compute_bfs(argmax_grid)
        is_belief_optimal_argmax = (
            predicted_action is not None and
            argmax_bfs.is_optimal_action(y, x, predicted_action)
        )
        is_belief_optimal_bayes = (
            predicted_action is not None and
            belief_result.is_bayes_optimal(predicted_action)
        )

        belief_regret = belief_result.get_belief_regret(predicted_action) if predicted_action else 0.0
    else:
        # No decoder - use true grid as belief (perfect belief baseline)
        belief_optimal_action = true_optimal[0] if true_optimal else None
        is_belief_optimal_argmax = predicted_action in true_optimal if predicted_action else False
        is_belief_optimal_bayes = is_belief_optimal_argmax
        belief_regret = 0.0

    # Check true optimality
    is_true_optimal = predicted_action in true_optimal if predicted_action else False

    # Compute attribution
    if predicted_action and not is_true_optimal:
        misbelief_explained = is_belief_optimal_bayes
        policy_noise = not is_belief_optimal_bayes
    else:
        misbelief_explained = False
        policy_noise = False

    # True regret
    true_regret = 0.0 if is_true_optimal else 1.0

    return CellEvalResult(
        grid_id=grid_id,
        cell_y=y,
        cell_x=x,
        predicted_action=predicted_action,
        predicted_dist=predicted_dist,
        true_optimal_actions=true_optimal,
        is_true_optimal=is_true_optimal,
        true_distance=true_distance,
        belief_optimal_action=belief_optimal_action,
        is_belief_optimal_argmax=is_belief_optimal_argmax,
        is_belief_optimal_bayes=is_belief_optimal_bayes,
        misbelief_explained=misbelief_explained,
        policy_noise=policy_noise,
        true_regret=true_regret,
        belief_regret=belief_regret,
        grid_size=grid.size,
        complexity=grid.complexity,
    )


def evaluate_grid(
    grid: Grid,
    llm_client: LLMClient,
    decoder: CogMapDecoder | None = None,
    n_cells: int | None = None,
    n_belief_samples: int = 20,
    seed: int = 42,
    progress_callback: Callable[[int, int], None] | None = None,
) -> GridEvalResult:
    """Evaluate model on a single grid.

    Args:
        grid: Grid instance
        llm_client: LLM client
        decoder: Optional decoder for belief extraction
        n_cells: Number of cells to evaluate (None = all open cells)
        n_belief_samples: Number of belief samples
        seed: Random seed for cell selection
        progress_callback: Optional progress callback(current, total)

    Returns:
        GridEvalResult with per-cell and aggregate metrics
    """
    rng = np.random.RandomState(seed)

    grid_id = f"s{grid.size}_c{grid.complexity:.1f}_seed{grid.seed}"

    # Find open cells
    open_cells = []
    for y in range(grid.size):
        for x in range(grid.size):
            if grid.grid[y][x] in ("_", "A"):
                open_cells.append((y, x))

    # Select cells to evaluate
    if n_cells is not None and n_cells < len(open_cells):
        indices = rng.choice(len(open_cells), size=n_cells, replace=False)
        cells_to_eval = [open_cells[i] for i in indices]
    else:
        cells_to_eval = open_cells

    result = GridEvalResult(
        grid_id=grid_id,
        grid_size=grid.size,
        complexity=grid.complexity,
        seed=grid.seed,
    )

    # Get activation (dummy for now)
    activation = None
    if decoder is not None:
        activation = np.random.randn(decoder.hidden_dim).astype(np.float32)

    # Evaluate each cell
    for i, cell_pos in enumerate(cells_to_eval):
        if progress_callback:
            progress_callback(i, len(cells_to_eval))

        cell_result = evaluate_cell(
            grid, cell_pos, llm_client, decoder, activation,
            n_belief_samples=n_belief_samples, grid_id=grid_id,
        )
        result.cell_results.append(cell_result)

    result.compute_aggregates()
    return result


def run_belief_optimality_experiment(
    grids: list[Grid],
    llm_client: LLMClient,
    decoder: CogMapDecoder | None = None,
    n_cells_per_grid: int = 25,
    n_belief_samples: int = 20,
    output_dir: Path | str | None = None,
    seed: int = 42,
) -> tuple[list[GridEvalResult], dict]:
    """Run full belief-optimality experiment.

    Args:
        grids: List of grids to evaluate
        llm_client: LLM client
        decoder: Optional decoder
        n_cells_per_grid: Number of cells to evaluate per grid
        n_belief_samples: Number of belief samples
        output_dir: Optional output directory
        seed: Random seed

    Returns:
        Tuple of (list of results, aggregate metrics dict)
    """
    results = []

    for i, grid in enumerate(grids):
        print(f"Evaluating grid {i+1}/{len(grids)}: {grid.size}x{grid.size}, c={grid.complexity:.1f}")

        result = evaluate_grid(
            grid, llm_client, decoder,
            n_cells=n_cells_per_grid,
            n_belief_samples=n_belief_samples,
            seed=seed + i,
        )
        results.append(result)

    # Compute aggregate metrics
    all_cells = [c for r in results for c in r.cell_results]
    valid_cells = [c for c in all_cells if c.predicted_action is not None]

    if valid_cells:
        aggregate = {
            "n_grids": len(results),
            "n_cells": len(valid_cells),
            "true_opt_accuracy": np.mean([c.is_true_optimal for c in valid_cells]),
            "belief_opt_accuracy_argmax": np.mean([c.is_belief_optimal_argmax for c in valid_cells]),
            "belief_opt_accuracy_bayes": np.mean([c.is_belief_optimal_bayes for c in valid_cells]),
            "mean_true_regret": np.mean([c.true_regret for c in valid_cells]),
            "mean_belief_regret": np.mean([c.belief_regret for c in valid_cells]),
        }

        mistakes = [c for c in valid_cells if not c.is_true_optimal]
        if mistakes:
            aggregate["misbelief_explained_rate"] = np.mean([c.misbelief_explained for c in mistakes])
            aggregate["policy_noise_rate"] = np.mean([c.policy_noise for c in mistakes])
        else:
            aggregate["misbelief_explained_rate"] = 0.0
            aggregate["policy_noise_rate"] = 0.0

        # Per-size and per-complexity breakdowns
        aggregate["per_size"] = {}
        for size in sorted(set(c.grid_size for c in valid_cells)):
            cells = [c for c in valid_cells if c.grid_size == size]
            aggregate["per_size"][size] = {
                "n": len(cells),
                "true_opt_accuracy": np.mean([c.is_true_optimal for c in cells]),
            }

        aggregate["per_complexity"] = {}
        for comp in sorted(set(c.complexity for c in valid_cells)):
            cells = [c for c in valid_cells if c.complexity == comp]
            aggregate["per_complexity"][comp] = {
                "n": len(cells),
                "true_opt_accuracy": np.mean([c.is_true_optimal for c in cells]),
            }
    else:
        aggregate = {"error": "No valid predictions"}

    # Save results if output_dir provided
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Raw results
        raw_data = [c.to_dict() for r in results for c in r.cell_results]
        pd.DataFrame(raw_data).to_csv(output_dir / "raw.csv", index=False)

        # Aggregate results
        agg_data = [r.to_dict() for r in results]
        pd.DataFrame(agg_data).to_csv(output_dir / "agg.csv", index=False)

        # Summary
        with open(output_dir / "summary.json", "w") as f:
            json.dump(aggregate, f, indent=2)

    return results, aggregate


if __name__ == "__main__":
    print("Testing belief-optimality experiment...")

    # Generate test grids
    grids = generate_dataset(
        sizes=[7, 9],
        complexities=[0.0, 0.5],
        grids_per_config=2,
        base_seed=42,
    )
    print(f"Generated {len(grids)} grids")

    # Create dummy LLM client
    llm = DummyLLMClient(seed=123)

    # Create dummy decoder
    decoder = create_dummy_decoder(hidden_dim=64)

    # Run experiment
    results, aggregate = run_belief_optimality_experiment(
        grids[:4],  # Just test with a few grids
        llm,
        decoder,
        n_cells_per_grid=5,
        n_belief_samples=10,
    )

    print(f"\nAggregate results:")
    for key, value in aggregate.items():
        if not isinstance(value, dict):
            print(f"  {key}: {value}")
