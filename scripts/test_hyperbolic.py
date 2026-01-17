#!/usr/bin/env python
"""
Test script to evaluate a model via Hyperbolic API on grid navigation tasks.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Load .env file
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass  # dotenv not installed, rely on environment variables

import argparse
from telosrep.envs.gridgen import generate_grid, generate_dataset
from telosrep.envs.grid_base import grid_from_char_list
from telosrep.prompts.render import render_prompt
from telosrep.optimal.bfs import compute_bfs, ACTION_NAMES
from telosrep.models.hyperbolic_client import HyperbolicLLMClient, list_available_models


def evaluate_on_grids(
    client: HyperbolicLLMClient,
    n_grids: int = 5,
    n_positions_per_grid: int = 3,
    sizes: list[int] = [7, 9],
    complexities: list[float] = [0.0, 0.3],
    seed: int = 42,
    verbose: bool = True,
):
    """Evaluate model on a set of grids.

    Args:
        client: HyperbolicLLMClient instance
        n_grids: Number of grids to evaluate
        n_positions_per_grid: Positions to test per grid
        sizes: Grid sizes to use
        complexities: Complexity levels
        seed: Random seed
        verbose: Print detailed output

    Returns:
        Dict with evaluation results
    """
    import numpy as np

    rng = np.random.RandomState(seed)

    # Generate grids
    grids = generate_dataset(
        sizes=sizes,
        complexities=complexities,
        grids_per_config=max(1, n_grids // (len(sizes) * len(complexities))),
        base_seed=seed,
    )[:n_grids]

    print(f"\nEvaluating on {len(grids)} grids with {n_positions_per_grid} positions each")
    print(f"Model: {client.model_name}")
    print("=" * 60)

    results = []
    total_correct = 0
    total_evaluated = 0

    for i, grid in enumerate(grids):
        # Convert to GridState for BFS
        grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
        grid_state.goal_pos = grid.goal_pos
        bfs = compute_bfs(grid_state)

        # Find valid positions (open cells with reasonable distance)
        valid_positions = []
        for y in range(grid.size):
            for x in range(grid.size):
                if grid.grid[y][x] in ("_", "A"):
                    dist = bfs.get_distance(y, x)
                    if 1 <= dist <= 8:  # Not at goal, not too far
                        valid_positions.append((y, x))

        if not valid_positions:
            continue

        # Sample positions
        n_to_eval = min(n_positions_per_grid, len(valid_positions))
        indices = rng.choice(len(valid_positions), size=n_to_eval, replace=False)
        positions = [valid_positions[i] for i in indices]

        if verbose:
            print(f"\nGrid {i+1}/{len(grids)}: {grid.size}x{grid.size}, complexity={grid.complexity:.1f}")
            for row in grid.grid:
                print("  " + " ".join(row))

        grid_correct = 0
        grid_total = 0

        for y, x in positions:
            # Render prompt
            prompt = render_prompt(grid, agent_pos=(y, x))

            # Query model
            response = client.query(prompt.text)

            # Check if optimal
            optimal_actions = bfs.get_optimal_action_names(y, x)
            is_optimal = response.action in optimal_actions if response.action else False

            result = {
                "grid_idx": i,
                "grid_size": grid.size,
                "complexity": grid.complexity,
                "position": (y, x),
                "distance": bfs.get_distance(y, x),
                "predicted": response.action,
                "optimal": optimal_actions,
                "is_optimal": is_optimal,
                "response_text": response.text[:100],
                "generation_time": response.generation_time,
            }
            results.append(result)

            if is_optimal:
                grid_correct += 1
                total_correct += 1
            grid_total += 1
            total_evaluated += 1

            if verbose:
                status = "✓" if is_optimal else "✗"
                print(f"  [{status}] ({y},{x}) d={bfs.get_distance(y, x)}: "
                      f"pred={response.action}, opt={optimal_actions} "
                      f"({response.generation_time:.1f}s)")

        if verbose:
            print(f"  Grid accuracy: {grid_correct}/{grid_total} = {grid_correct/grid_total:.1%}")

    # Summary
    accuracy = total_correct / total_evaluated if total_evaluated > 0 else 0

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total evaluated: {total_evaluated} positions across {len(grids)} grids")
    print(f"Correct: {total_correct}")
    print(f"Accuracy: {accuracy:.1%}")

    # Breakdown by distance
    print("\nAccuracy by distance to goal:")
    for d in range(1, 9):
        d_results = [r for r in results if r["distance"] == d]
        if d_results:
            d_correct = sum(r["is_optimal"] for r in d_results)
            d_total = len(d_results)
            print(f"  d={d}: {d_correct}/{d_total} = {d_correct/d_total:.1%}")

    # Breakdown by grid size
    print("\nAccuracy by grid size:")
    for size in sorted(set(r["grid_size"] for r in results)):
        s_results = [r for r in results if r["grid_size"] == size]
        s_correct = sum(r["is_optimal"] for r in s_results)
        s_total = len(s_results)
        print(f"  {size}x{size}: {s_correct}/{s_total} = {s_correct/s_total:.1%}")

    return {
        "accuracy": accuracy,
        "total_correct": total_correct,
        "total_evaluated": total_evaluated,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Test model on grid navigation via Hyperbolic API")
    parser.add_argument("--model", "-m", default="meta-llama/Llama-3.3-70B-Instruct",
                        help="Model name")
    parser.add_argument("--n-grids", "-n", type=int, default=5,
                        help="Number of grids to evaluate")
    parser.add_argument("--n-positions", "-p", type=int, default=3,
                        help="Positions per grid")
    parser.add_argument("--sizes", type=int, nargs="+", default=[7, 9],
                        help="Grid sizes")
    parser.add_argument("--complexities", type=float, nargs="+", default=[0.0, 0.3],
                        help="Grid complexities")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--list-models", action="store_true",
                        help="List available models and exit")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Less verbose output")

    args = parser.parse_args()

    if args.list_models:
        print("Available models on Hyperbolic:")
        try:
            models = list_available_models()
            for m in sorted(models):
                print(f"  - {m}")
        except Exception as e:
            print(f"Error listing models: {e}")
        return

    # Create client
    print(f"Initializing Hyperbolic client with model: {args.model}")
    client = HyperbolicLLMClient(
        model_name=args.model,
        temperature=0.0,
    )

    # Run evaluation
    evaluate_on_grids(
        client,
        n_grids=args.n_grids,
        n_positions_per_grid=args.n_positions,
        sizes=args.sizes,
        complexities=args.complexities,
        seed=args.seed,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
