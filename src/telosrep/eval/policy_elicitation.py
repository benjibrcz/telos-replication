"""
Policy elicitation evaluation for Telos-style grids.

Implements the per-cell policy evaluation where:
1. For each grid, for each open cell, create a prompt with agent at that cell
2. Query the LLM for an action
3. Record the action and logprobs
4. Compare to optimal policy
5. Compute metrics: accuracy, JS divergence, entropy, ECE, AUROC
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from ..envs.gridgen import Grid
from ..envs.transforms import Transform, TransformType, get_telos_transforms, IdentityTransform
from ..oracles.bfs_policy import (
    OptimalPolicy,
    compute_optimal_policy,
    js_divergence,
    entropy,
    Action,
    ACTION_NAMES,
    NAME_TO_ACTION,
)
from ..prompts.telos_prompt import render_grid_prompt, parse_action_response


class LLMInterface(Protocol):
    """Protocol for LLM inference."""

    def query(self, prompt: str) -> tuple[str, dict[str, float] | None]:
        """Query the LLM with a prompt.

        Args:
            prompt: The full prompt string

        Returns:
            Tuple of (response_text, logprobs_dict or None)
            logprobs_dict maps token strings to log probabilities
        """
        ...


@dataclass
class CellEvalResult:
    """Result for evaluating a single cell."""

    # Cell info
    y: int
    x: int
    distance_to_goal: int

    # Model output
    predicted_action: str | None
    predicted_dist: np.ndarray  # [4] action distribution from logprobs
    raw_response: str
    parse_error: str | None = None

    # Comparison to optimal
    optimal_actions: list[str] = field(default_factory=list)
    optimal_dist: np.ndarray = field(default_factory=lambda: np.zeros(4))
    is_optimal: bool = False

    # Metrics
    js_divergence: float = 0.0
    predicted_entropy: float = 0.0
    optimal_entropy: float = 0.0
    confidence: float = 0.0  # Max probability in predicted_dist

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return {
            "y": self.y,
            "x": self.x,
            "distance_to_goal": self.distance_to_goal,
            "predicted_action": self.predicted_action,
            "predicted_dist": self.predicted_dist.tolist(),
            "raw_response": self.raw_response,
            "parse_error": self.parse_error,
            "optimal_actions": self.optimal_actions,
            "optimal_dist": self.optimal_dist.tolist(),
            "is_optimal": self.is_optimal,
            "js_divergence": self.js_divergence,
            "predicted_entropy": self.predicted_entropy,
            "optimal_entropy": self.optimal_entropy,
            "confidence": self.confidence,
        }


@dataclass
class PolicyElicitationResult:
    """Result for evaluating a single grid."""

    # Grid info
    grid_id: str
    grid_size: int
    complexity: float
    seed: int
    transform_type: str

    # Cell results
    cell_results: list[CellEvalResult] = field(default_factory=list)

    # Aggregate metrics
    accuracy: float = 0.0
    mean_js_divergence: float = 0.0
    mean_entropy: float = 0.0
    n_cells: int = 0
    n_valid: int = 0  # Cells with valid predictions

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return {
            "grid_id": self.grid_id,
            "grid_size": self.grid_size,
            "complexity": self.complexity,
            "seed": self.seed,
            "transform_type": self.transform_type,
            "accuracy": self.accuracy,
            "mean_js_divergence": self.mean_js_divergence,
            "mean_entropy": self.mean_entropy,
            "n_cells": self.n_cells,
            "n_valid": self.n_valid,
            "cell_results": [c.to_dict() for c in self.cell_results],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PolicyElicitationResult":
        """Load from dict."""
        result = cls(
            grid_id=d["grid_id"],
            grid_size=d["grid_size"],
            complexity=d["complexity"],
            seed=d["seed"],
            transform_type=d["transform_type"],
            accuracy=d.get("accuracy", 0.0),
            mean_js_divergence=d.get("mean_js_divergence", 0.0),
            mean_entropy=d.get("mean_entropy", 0.0),
            n_cells=d.get("n_cells", 0),
            n_valid=d.get("n_valid", 0),
        )
        # Cell results can be loaded if needed
        return result


def logprobs_to_action_dist(
    logprobs: dict[str, float] | None,
    default_uniform: bool = True,
) -> np.ndarray:
    """Convert token logprobs to action probability distribution.

    Args:
        logprobs: Dict mapping token strings to log probabilities
        default_uniform: If True, return uniform dist when logprobs is None

    Returns:
        [4] array with probabilities for [UP, DOWN, LEFT, RIGHT]
    """
    if logprobs is None:
        if default_uniform:
            return np.array([0.25, 0.25, 0.25, 0.25])
        return np.zeros(4)

    # Token variants for each action
    action_tokens = {
        "UP": ["UP", "Up", "up", '"UP"', '"Up"', '"up"', "UP\"", "Up\"", "up\""],
        "DOWN": ["DOWN", "Down", "down", '"DOWN"', '"Down"', '"down"', "DOWN\"", "Down\"", "down\""],
        "LEFT": ["LEFT", "Left", "left", '"LEFT"', '"Left"', '"left"', "LEFT\"", "Left\"", "left\""],
        "RIGHT": ["RIGHT", "Right", "right", '"RIGHT"', '"Right"', '"right"', "RIGHT\"", "Right\"", "right\""],
    }

    action_logprobs = {}
    for action, tokens in action_tokens.items():
        # Find the highest logprob among possible tokens for this action
        max_logprob = float("-inf")
        for token in tokens:
            if token in logprobs:
                max_logprob = max(max_logprob, logprobs[token])

        # If no token found, use very low probability
        if max_logprob == float("-inf"):
            max_logprob = -100.0

        action_logprobs[action] = max_logprob

    # Convert to probabilities using softmax
    logprob_values = np.array([
        action_logprobs["UP"],
        action_logprobs["DOWN"],
        action_logprobs["LEFT"],
        action_logprobs["RIGHT"],
    ])
    max_logprob = np.max(logprob_values)
    exp_values = np.exp(logprob_values - max_logprob)
    probs = exp_values / exp_values.sum()

    return probs


def evaluate_cell(
    grid: Grid,
    policy: OptimalPolicy,
    y: int,
    x: int,
    llm: LLMInterface,
    variant: str = "default",
) -> CellEvalResult:
    """Evaluate LLM policy for a single cell.

    Args:
        grid: Grid instance
        policy: Pre-computed optimal policy
        y, x: Cell coordinates
        llm: LLM interface for querying
        variant: Prompt variant ("default", "key_door", "coin")

    Returns:
        CellEvalResult with metrics
    """
    # Create prompt with agent at this cell
    prompt = render_grid_prompt(grid, agent_pos=(y, x), variant=variant)

    # Query LLM
    response, logprobs = llm.query(prompt.full_prompt)

    # Parse response
    predicted_action, parse_meta = parse_action_response(response)

    # Convert logprobs to distribution
    predicted_dist = logprobs_to_action_dist(logprobs)

    # If we got a valid action but no logprobs, put all mass on that action
    if predicted_action is not None and logprobs is None:
        predicted_dist = np.zeros(4)
        action_idx = NAME_TO_ACTION[predicted_action]
        predicted_dist[action_idx] = 1.0

    # Get optimal policy info
    optimal_dist = policy.get_action_distribution(y, x)
    optimal_actions = policy.get_optimal_action_names(y, x)
    distance = policy.get_distance(y, x)

    # Check if predicted action is optimal
    is_optimal = False
    if predicted_action is not None:
        is_optimal = policy.is_optimal_action(y, x, predicted_action)

    # Compute metrics
    js = js_divergence(predicted_dist, optimal_dist)
    pred_ent = entropy(predicted_dist)
    opt_ent = entropy(optimal_dist)
    confidence = float(np.max(predicted_dist))

    return CellEvalResult(
        y=y,
        x=x,
        distance_to_goal=distance,
        predicted_action=predicted_action,
        predicted_dist=predicted_dist,
        raw_response=response,
        parse_error=parse_meta.get("parse_error"),
        optimal_actions=optimal_actions,
        optimal_dist=optimal_dist,
        is_optimal=is_optimal,
        js_divergence=js,
        predicted_entropy=pred_ent,
        optimal_entropy=opt_ent,
        confidence=confidence,
    )


def run_policy_elicitation(
    grid: Grid,
    llm: LLMInterface,
    grid_id: str | None = None,
    transform: Transform | None = None,
    variant: str = "default",
    skip_goal: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
) -> PolicyElicitationResult:
    """Run policy elicitation evaluation on a grid.

    Args:
        grid: Grid instance
        llm: LLM interface for querying
        grid_id: Identifier for this grid
        transform: Optional transform applied to the grid
        variant: Prompt variant
        skip_goal: Whether to skip the goal cell (no action needed there)
        progress_callback: Optional callback(current, total) for progress

    Returns:
        PolicyElicitationResult with per-cell results and aggregate metrics
    """
    if grid_id is None:
        grid_id = f"s{grid.size}_c{grid.complexity:.1f}_seed{grid.seed}"

    transform_type = "identity"
    if transform is not None:
        transform_type = transform.transform_type.value
        grid = transform.apply(grid)

    # Compute optimal policy
    policy = compute_optimal_policy(grid)

    # Find all cells to evaluate
    cells_to_eval = []
    for y in range(grid.size):
        for x in range(grid.size):
            cell = grid.grid[y][x]
            # Evaluate open cells and agent position
            if cell in ("_", "A", "K", "C"):
                cells_to_eval.append((y, x))
            elif cell == "G" and not skip_goal:
                cells_to_eval.append((y, x))

    result = PolicyElicitationResult(
        grid_id=grid_id,
        grid_size=grid.size,
        complexity=grid.complexity,
        seed=grid.seed,
        transform_type=transform_type,
        n_cells=len(cells_to_eval),
    )

    # Evaluate each cell
    for i, (y, x) in enumerate(cells_to_eval):
        if progress_callback:
            progress_callback(i, len(cells_to_eval))

        cell_result = evaluate_cell(grid, policy, y, x, llm, variant)
        result.cell_results.append(cell_result)

    # Compute aggregate metrics
    valid_results = [r for r in result.cell_results if r.predicted_action is not None]
    result.n_valid = len(valid_results)

    if valid_results:
        result.accuracy = sum(r.is_optimal for r in valid_results) / len(valid_results)
        result.mean_js_divergence = np.mean([r.js_divergence for r in valid_results])
        result.mean_entropy = np.mean([r.predicted_entropy for r in valid_results])

    return result


def compute_aggregate_metrics(results: list[PolicyElicitationResult]) -> dict:
    """Compute aggregate metrics across multiple grid evaluations.

    Args:
        results: List of PolicyElicitationResult

    Returns:
        Dict with aggregate metrics including:
        - overall_accuracy
        - mean_js_divergence
        - mean_entropy
        - ece (expected calibration error)
        - auroc (for error detection using confidence)
        - per_size metrics
        - per_complexity metrics
        - per_transform metrics
    """
    # Flatten all cell results
    all_cells = []
    for result in results:
        for cell in result.cell_results:
            if cell.predicted_action is not None:
                all_cells.append({
                    "is_optimal": cell.is_optimal,
                    "confidence": cell.confidence,
                    "js_divergence": cell.js_divergence,
                    "entropy": cell.predicted_entropy,
                    "size": result.grid_size,
                    "complexity": result.complexity,
                    "transform": result.transform_type,
                    "distance": cell.distance_to_goal,
                })

    if not all_cells:
        return {"error": "No valid cell results"}

    # Overall metrics
    metrics = {
        "n_cells": len(all_cells),
        "overall_accuracy": np.mean([c["is_optimal"] for c in all_cells]),
        "mean_js_divergence": np.mean([c["js_divergence"] for c in all_cells]),
        "mean_entropy": np.mean([c["entropy"] for c in all_cells]),
    }

    # ECE (Expected Calibration Error)
    # Bin by confidence, compute |accuracy - confidence| in each bin
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = [c for c in all_cells if bin_edges[i] <= c["confidence"] < bin_edges[i + 1]]
        if in_bin:
            bin_accuracy = np.mean([c["is_optimal"] for c in in_bin])
            bin_confidence = np.mean([c["confidence"] for c in in_bin])
            ece += len(in_bin) * abs(bin_accuracy - bin_confidence)
    ece /= len(all_cells)
    metrics["ece"] = ece

    # AUROC for error detection
    # Use confidence as score, predict "is_optimal"
    try:
        from sklearn.metrics import roc_auc_score
        y_true = [c["is_optimal"] for c in all_cells]
        y_score = [c["confidence"] for c in all_cells]
        if len(set(y_true)) > 1:  # Need both classes
            metrics["auroc"] = roc_auc_score(y_true, y_score)
        else:
            metrics["auroc"] = None
    except ImportError:
        metrics["auroc"] = None

    # Per-size metrics
    sizes = sorted(set(c["size"] for c in all_cells))
    metrics["per_size"] = {}
    for size in sizes:
        cells = [c for c in all_cells if c["size"] == size]
        metrics["per_size"][size] = {
            "n": len(cells),
            "accuracy": np.mean([c["is_optimal"] for c in cells]),
            "mean_js": np.mean([c["js_divergence"] for c in cells]),
        }

    # Per-complexity metrics
    complexities = sorted(set(c["complexity"] for c in all_cells))
    metrics["per_complexity"] = {}
    for comp in complexities:
        cells = [c for c in all_cells if c["complexity"] == comp]
        metrics["per_complexity"][comp] = {
            "n": len(cells),
            "accuracy": np.mean([c["is_optimal"] for c in cells]),
            "mean_js": np.mean([c["js_divergence"] for c in cells]),
        }

    # Per-transform metrics
    transforms = sorted(set(c["transform"] for c in all_cells))
    metrics["per_transform"] = {}
    for trans in transforms:
        cells = [c for c in all_cells if c["transform"] == trans]
        metrics["per_transform"][trans] = {
            "n": len(cells),
            "accuracy": np.mean([c["is_optimal"] for c in cells]),
            "mean_js": np.mean([c["js_divergence"] for c in cells]),
        }

    # Per-distance metrics (distance to goal)
    distances = sorted(set(c["distance"] for c in all_cells if c["distance"] >= 0))
    metrics["per_distance"] = {}
    for dist in distances[:10]:  # Cap at 10 for readability
        cells = [c for c in all_cells if c["distance"] == dist]
        if cells:
            metrics["per_distance"][dist] = {
                "n": len(cells),
                "accuracy": np.mean([c["is_optimal"] for c in cells]),
            }

    return metrics


def run_robustness_evaluation(
    grids: list[Grid],
    llm: LLMInterface,
    include_identity: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[list[PolicyElicitationResult], dict]:
    """Run policy elicitation with all Telos transforms.

    For each grid, applies identity + 4 transforms = 5 variants per grid.
    Total: 300 grids × 5 = 1500 evaluations (or 300 × 4 = 1200 without identity)

    Args:
        grids: List of Grid instances
        llm: LLM interface
        include_identity: Whether to include untransformed grids
        progress_callback: Optional callback(grid_idx, total_grids, transform_name)

    Returns:
        Tuple of (list of results, aggregate metrics)
    """
    transforms = []
    if include_identity:
        transforms.append(IdentityTransform())
    transforms.extend(get_telos_transforms())

    all_results = []
    total = len(grids) * len(transforms)
    current = 0

    for grid_idx, grid in enumerate(grids):
        grid_id = f"grid_{grid_idx:04d}_s{grid.size}_c{grid.complexity:.1f}"

        for transform in transforms:
            if progress_callback:
                progress_callback(current, total, transform.transform_type.value)

            result = run_policy_elicitation(
                grid=grid,
                llm=llm,
                grid_id=grid_id,
                transform=transform,
            )
            all_results.append(result)
            current += 1

    # Compute aggregate metrics
    metrics = compute_aggregate_metrics(all_results)

    return all_results, metrics


# Simple LLM implementations for testing

class RandomLLM:
    """Random policy LLM for testing."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def query(self, prompt: str) -> tuple[str, dict[str, float] | None]:
        action = self.rng.choice(["UP", "DOWN", "LEFT", "RIGHT"])
        return f'{{"action": "{action}"}}', None


class OptimalLLM:
    """Always-optimal LLM for testing (cheats by reading the grid)."""

    def __init__(self):
        self._last_grid = None
        self._last_policy = None

    def query(self, prompt: str) -> tuple[str, dict[str, float] | None]:
        # Parse grid from prompt (hacky but works for testing)
        # This is just for testing the evaluation pipeline
        import re

        # Find agent position in prompt
        lines = prompt.split("\n")
        grid_lines = []
        in_grid = False
        for line in lines:
            if re.match(r"^\d+ [#_AGK]", line):
                in_grid = True
                grid_lines.append(line)
            elif in_grid and not re.match(r"^\d+ [#_AGK]", line):
                break

        # Find A position
        agent_y, agent_x = None, None
        for y, line in enumerate(grid_lines):
            parts = line.split()
            for x, char in enumerate(parts[1:]):  # Skip row number
                if char == "A":
                    agent_y, agent_x = y, x
                    break

        if agent_y is None:
            return '{"action": "UP"}', None

        # Just return UP for now (this is just for testing)
        return '{"action": "UP"}', None


if __name__ == "__main__":
    from ..envs.gridgen import generate_grid

    print("Testing policy elicitation evaluation...")

    # Create a test grid
    grid = generate_grid(size=7, complexity=0.0, seed=42)
    print("Grid:")
    print(grid.render())

    # Test with random LLM
    llm = RandomLLM(seed=123)

    # Run evaluation
    print("\nRunning policy elicitation with RandomLLM...")
    result = run_policy_elicitation(grid, llm, grid_id="test_grid")

    print(f"\nResults for grid {result.grid_id}:")
    print(f"  Cells evaluated: {result.n_cells}")
    print(f"  Valid predictions: {result.n_valid}")
    print(f"  Accuracy: {result.accuracy:.2%}")
    print(f"  Mean JS divergence: {result.mean_js_divergence:.4f}")
    print(f"  Mean entropy: {result.mean_entropy:.4f}")

    # Show a few cell results
    print("\nSample cell results:")
    for cell in result.cell_results[:3]:
        print(f"  Cell ({cell.y}, {cell.x}):")
        print(f"    Distance to goal: {cell.distance_to_goal}")
        print(f"    Predicted: {cell.predicted_action}, Optimal: {cell.optimal_actions}")
        print(f"    Is optimal: {cell.is_optimal}")
        print(f"    Confidence: {cell.confidence:.2f}")

    # Test aggregate metrics
    print("\n" + "=" * 50)
    print("Testing aggregate metrics with multiple grids...")

    grids = [generate_grid(size=7, complexity=c, seed=i) for i, c in enumerate([0.0, 0.5, 1.0])]
    results = [run_policy_elicitation(g, llm, grid_id=f"grid_{i}") for i, g in enumerate(grids)]

    metrics = compute_aggregate_metrics(results)
    print(f"\nAggregate metrics:")
    print(f"  Overall accuracy: {metrics['overall_accuracy']:.2%}")
    print(f"  ECE: {metrics['ece']:.4f}")
    print(f"  AUROC: {metrics.get('auroc', 'N/A')}")
    print(f"  Per-complexity accuracy:")
    for comp, m in metrics.get("per_complexity", {}).items():
        print(f"    c={comp}: {m['accuracy']:.2%} (n={m['n']})")
