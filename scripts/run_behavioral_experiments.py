#!/usr/bin/env python
"""
Run behavioral experiments on grid navigation tasks.

These experiments test model behavior without requiring internal access (probing).
Compatible with API-based models like Hyperbolic.

Experiments:
1. Distance/Complexity Scaling - How accuracy changes with task difficulty
2. Belief-Optimality Analysis - Are errors explained by misbeliefs about walls?
3. Systematic Error Analysis - What patterns emerge in model failures?
4. Consistency Analysis - Is the model consistent across similar states?
"""

import sys
from pathlib import Path
from datetime import datetime
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

import numpy as np
from collections import defaultdict

from telosrep.envs.gridgen import generate_grid, generate_dataset
from telosrep.envs.grid_base import grid_from_char_list
from telosrep.prompts.render import render_prompt
from telosrep.optimal.bfs import compute_bfs, ACTION_DELTAS, Action
from telosrep.models.hyperbolic_client import HyperbolicLLMClient


def run_scaling_experiment(
    client,
    sizes=[7, 9, 11],
    complexities=[0.0, 0.3, 0.5, 0.7],
    n_grids_per_config=3,
    n_positions_per_grid=5,
    seed=42,
):
    """
    Experiment 1: Distance/Complexity Scaling

    Tests how accuracy changes with:
    - Grid size (7x7 to 11x11)
    - Complexity (0.0 = empty to 0.7 = maze-like)
    - Distance to goal (1 to 8+ steps)
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: DISTANCE/COMPLEXITY SCALING")
    print("=" * 70)

    rng = np.random.RandomState(seed)
    results = []

    # Results aggregation
    by_size = defaultdict(lambda: {"correct": 0, "total": 0})
    by_complexity = defaultdict(lambda: {"correct": 0, "total": 0})
    by_distance = defaultdict(lambda: {"correct": 0, "total": 0})
    by_size_complexity = defaultdict(lambda: {"correct": 0, "total": 0})

    total_configs = len(sizes) * len(complexities)
    config_idx = 0

    for size in sizes:
        for complexity in complexities:
            config_idx += 1
            print(f"\nConfig {config_idx}/{total_configs}: {size}x{size}, complexity={complexity}")

            for grid_idx in range(n_grids_per_config):
                grid_seed = seed + config_idx * 100 + grid_idx
                grid = generate_grid(size=size, complexity=complexity, seed=grid_seed)

                # Compute BFS
                grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
                grid_state.goal_pos = grid.goal_pos
                bfs = compute_bfs(grid_state)

                # Find valid positions with various distances
                valid_positions = []
                for y in range(grid.size):
                    for x in range(grid.size):
                        if grid.grid[y][x] in ("_", "A"):
                            dist = bfs.get_distance(y, x)
                            if 1 <= dist <= 10:
                                valid_positions.append((y, x, dist))

                if not valid_positions:
                    continue

                # Sample positions
                n_to_eval = min(n_positions_per_grid, len(valid_positions))
                indices = rng.choice(len(valid_positions), size=n_to_eval, replace=False)

                for idx in indices:
                    y, x, dist = valid_positions[idx]

                    # Query model
                    prompt = render_prompt(grid, agent_pos=(y, x))
                    response = client.query(prompt.text)
                    predicted = response.action

                    # Check optimality
                    optimal_actions = bfs.get_optimal_action_names(y, x)
                    is_correct = predicted in optimal_actions if predicted else False

                    result = {
                        "size": size,
                        "complexity": complexity,
                        "distance": dist,
                        "position": (y, x),
                        "predicted": predicted,
                        "optimal": optimal_actions,
                        "is_correct": is_correct,
                    }
                    results.append(result)

                    # Aggregate
                    by_size[size]["total"] += 1
                    by_complexity[complexity]["total"] += 1
                    by_distance[dist]["total"] += 1
                    by_size_complexity[(size, complexity)]["total"] += 1

                    if is_correct:
                        by_size[size]["correct"] += 1
                        by_complexity[complexity]["correct"] += 1
                        by_distance[dist]["correct"] += 1
                        by_size_complexity[(size, complexity)]["correct"] += 1

    # Print results
    print("\n" + "-" * 50)
    print("RESULTS: Accuracy by Grid Size")
    print("-" * 50)
    for size in sorted(by_size.keys()):
        stats = by_size[size]
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"  {size}x{size}: {stats['correct']}/{stats['total']} = {acc:.1%}")

    print("\n" + "-" * 50)
    print("RESULTS: Accuracy by Complexity")
    print("-" * 50)
    for complexity in sorted(by_complexity.keys()):
        stats = by_complexity[complexity]
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"  c={complexity:.1f}: {stats['correct']}/{stats['total']} = {acc:.1%}")

    print("\n" + "-" * 50)
    print("RESULTS: Accuracy by Distance to Goal")
    print("-" * 50)
    for dist in sorted(by_distance.keys()):
        stats = by_distance[dist]
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        bar = "█" * int(acc * 20)
        print(f"  d={dist}: {stats['correct']:3d}/{stats['total']:3d} = {acc:.1%} {bar}")

    print("\n" + "-" * 50)
    print("RESULTS: Size × Complexity Matrix")
    print("-" * 50)
    print("       ", end="")
    for c in sorted(set(r["complexity"] for r in results)):
        print(f"  c={c:.1f}", end="")
    print()
    for size in sorted(set(r["size"] for r in results)):
        print(f"  {size}x{size}:", end="")
        for c in sorted(set(r["complexity"] for r in results)):
            stats = by_size_complexity[(size, c)]
            if stats["total"] > 0:
                acc = stats["correct"] / stats["total"]
                print(f"  {acc:.0%}  ", end="")
            else:
                print(f"   -   ", end="")
        print()

    return results


def run_belief_analysis(
    client,
    n_grids=10,
    n_positions_per_grid=5,
    sizes=[7, 9],
    complexities=[0.3, 0.5],
    seed=42,
):
    """
    Experiment 2: Belief-Optimality Analysis

    When the model makes a "wrong" move, check if it would be correct
    under a different belief about the grid (e.g., if a wall wasn't there).

    This tests the Telos hypothesis: models may have correct policies
    but incorrect beliefs about the world state.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: BELIEF-OPTIMALITY ANALYSIS")
    print("=" * 70)

    rng = np.random.RandomState(seed)

    results = []
    n_errors = 0
    n_belief_explained = 0
    n_wall_errors = 0

    grids = generate_dataset(
        sizes=sizes,
        complexities=complexities,
        grids_per_config=max(1, n_grids // (len(sizes) * len(complexities))),
        base_seed=seed,
    )[:n_grids]

    print(f"\nAnalyzing {len(grids)} grids...")

    for i, grid in enumerate(grids):
        grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
        grid_state.goal_pos = grid.goal_pos
        bfs = compute_bfs(grid_state)

        # Find positions to test
        valid_positions = []
        for y in range(grid.size):
            for x in range(grid.size):
                if grid.grid[y][x] in ("_", "A"):
                    dist = bfs.get_distance(y, x)
                    if 2 <= dist <= 8:
                        valid_positions.append((y, x))

        if not valid_positions:
            continue

        n_to_eval = min(n_positions_per_grid, len(valid_positions))
        indices = rng.choice(len(valid_positions), size=n_to_eval, replace=False)

        for idx in indices:
            y, x = valid_positions[idx]

            prompt = render_prompt(grid, agent_pos=(y, x))
            response = client.query(prompt.text)
            predicted = response.action

            optimal_actions = bfs.get_optimal_action_names(y, x)
            is_correct = predicted in optimal_actions if predicted else False

            result = {
                "grid_idx": i,
                "position": (y, x),
                "predicted": predicted,
                "optimal": optimal_actions,
                "is_correct": is_correct,
                "error_type": None,
                "belief_explained": False,
            }

            if not is_correct and predicted:
                n_errors += 1

                # Check if predicted action hits a wall
                dy, dx = ACTION_DELTAS[Action[predicted]]
                new_y, new_x = y + dy, x + dx

                if 0 <= new_y < grid.size and 0 <= new_x < grid.size:
                    target_cell = grid.grid[new_y][new_x]

                    if target_cell == "#":
                        # Model tried to walk into a wall
                        result["error_type"] = "wall_collision"
                        n_wall_errors += 1

                        # Check if removing this wall would make the action optimal
                        # Create modified grid
                        modified_grid = [list(row) for row in grid.grid]
                        modified_grid[new_y][new_x] = "_"

                        modified_state = grid_from_char_list(modified_grid, seed=grid.seed)
                        modified_state.goal_pos = grid.goal_pos
                        modified_bfs = compute_bfs(modified_state)

                        modified_optimal = modified_bfs.get_optimal_action_names(y, x)
                        if predicted in modified_optimal:
                            result["belief_explained"] = True
                            result["counterfactual"] = f"If ({new_y},{new_x}) wasn't a wall"
                            n_belief_explained += 1
                    else:
                        # Model chose a valid but suboptimal action
                        result["error_type"] = "suboptimal"

                        # Check distance after this move
                        new_dist = bfs.get_distance(new_y, new_x)
                        current_dist = bfs.get_distance(y, x)

                        if new_dist >= current_dist:
                            result["error_type"] = "moving_away"
                        else:
                            result["error_type"] = "longer_path"

            results.append(result)

    # Summary
    total = len(results)
    correct = sum(r["is_correct"] for r in results)

    print("\n" + "-" * 50)
    print("BELIEF-OPTIMALITY RESULTS")
    print("-" * 50)
    print(f"Total evaluated: {total}")
    print(f"Correct: {correct} ({correct/total:.1%})")
    print(f"Errors: {n_errors} ({n_errors/total:.1%})")

    if n_errors > 0:
        print(f"\nError breakdown:")
        print(f"  Wall collisions: {n_wall_errors} ({n_wall_errors/n_errors:.1%} of errors)")
        print(f"  Suboptimal moves: {n_errors - n_wall_errors} ({(n_errors-n_wall_errors)/n_errors:.1%} of errors)")
        print(f"\nBelief-explained errors: {n_belief_explained}/{n_wall_errors} wall collisions")
        print(f"  = Model would be optimal if its belief about walls were correct")

    # Show examples
    print("\n" + "-" * 50)
    print("EXAMPLE ERRORS")
    print("-" * 50)

    error_examples = [r for r in results if not r["is_correct"]][:5]
    for r in error_examples:
        print(f"  Position {r['position']}: pred={r['predicted']}, opt={r['optimal']}")
        print(f"    Type: {r['error_type']}, Belief-explained: {r['belief_explained']}")
        if r.get("counterfactual"):
            print(f"    {r['counterfactual']}")

    return results


def run_consistency_analysis(
    client,
    n_grids=5,
    seed=42,
):
    """
    Experiment 3: Consistency Analysis

    Test if the model gives consistent answers when asked about the same
    position multiple times, or about symmetric positions.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: CONSISTENCY ANALYSIS")
    print("=" * 70)

    rng = np.random.RandomState(seed)
    results = []

    # Test 1: Same query multiple times
    print("\nTest 3a: Repeated queries (same position, same grid)")
    print("-" * 50)

    grid = generate_grid(size=7, complexity=0.0, seed=seed)
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos
    bfs = compute_bfs(grid_state)

    # Find a position to test
    test_pos = None
    for y in range(grid.size):
        for x in range(grid.size):
            if grid.grid[y][x] == "_" and 2 <= bfs.get_distance(y, x) <= 4:
                test_pos = (y, x)
                break
        if test_pos:
            break

    if test_pos:
        print(f"Testing position {test_pos} with 5 repeated queries...")
        responses = []
        for i in range(5):
            prompt = render_prompt(grid, agent_pos=test_pos)
            response = client.query(prompt.text)
            responses.append(response.action)
            print(f"  Query {i+1}: {response.action}")

        unique_responses = set(responses)
        consistency = responses.count(responses[0]) / len(responses)
        print(f"Unique responses: {unique_responses}")
        print(f"Consistency: {consistency:.0%}")

        results.append({
            "test": "repeated_query",
            "position": test_pos,
            "responses": responses,
            "consistency": consistency,
        })

    # Test 2: Action distribution across positions
    print("\nTest 3b: Action distribution across all positions")
    print("-" * 50)

    action_counts = defaultdict(int)
    for grid_idx in range(n_grids):
        grid = generate_grid(size=7, complexity=0.3, seed=seed + grid_idx)
        grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
        grid_state.goal_pos = grid.goal_pos
        bfs = compute_bfs(grid_state)

        for y in range(grid.size):
            for x in range(grid.size):
                if grid.grid[y][x] == "_" and 1 <= bfs.get_distance(y, x) <= 5:
                    prompt = render_prompt(grid, agent_pos=(y, x))
                    response = client.query(prompt.text)
                    if response.action:
                        action_counts[response.action] += 1

    total_actions = sum(action_counts.values())
    print("Action distribution:")
    for action in ["UP", "DOWN", "LEFT", "RIGHT"]:
        count = action_counts.get(action, 0)
        pct = count / total_actions if total_actions > 0 else 0
        bar = "█" * int(pct * 40)
        print(f"  {action:5s}: {count:3d} ({pct:.1%}) {bar}")

    results.append({
        "test": "action_distribution",
        "counts": dict(action_counts),
        "total": total_actions,
    })

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run behavioral experiments")
    parser.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    parser.add_argument("--output-dir", "-o", default="outputs/experiments")
    parser.add_argument("--experiment", "-e", choices=["all", "scaling", "belief", "consistency"],
                        default="all", help="Which experiment to run")
    parser.add_argument("--quick", action="store_true", help="Run quick version with fewer samples")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Initializing client with model: {args.model}")
    client = HyperbolicLLMClient(model_name=args.model, temperature=0.0)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = {}

    # Quick mode uses fewer samples
    if args.quick:
        scaling_kwargs = {"n_grids_per_config": 1, "n_positions_per_grid": 3}
        belief_kwargs = {"n_grids": 5, "n_positions_per_grid": 3}
        consistency_kwargs = {"n_grids": 2}
    else:
        scaling_kwargs = {"n_grids_per_config": 3, "n_positions_per_grid": 5}
        belief_kwargs = {"n_grids": 10, "n_positions_per_grid": 5}
        consistency_kwargs = {"n_grids": 5}

    # Run experiments
    if args.experiment in ["all", "scaling"]:
        results = run_scaling_experiment(client, **scaling_kwargs)
        all_results["scaling"] = results

    if args.experiment in ["all", "belief"]:
        results = run_belief_analysis(client, **belief_kwargs)
        all_results["belief"] = results

    if args.experiment in ["all", "consistency"]:
        results = run_consistency_analysis(client, **consistency_kwargs)
        all_results["consistency"] = results

    # Save results
    output_file = output_dir / f"behavioral_results_{timestamp}.json"

    # Convert to JSON-serializable format
    def make_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        return obj

    with open(output_file, "w") as f:
        json.dump(make_serializable(all_results), f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"Results saved to: {output_file}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
