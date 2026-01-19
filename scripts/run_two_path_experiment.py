#!/usr/bin/env python
"""
Two-path experiment: Testing model's ability to detect distant blockages
and replan when a path is blocked.

Experiment 1: Distant Blockage Detection
- Two paths to goal, one blocked N steps from the fork
- Test if model chooses the unblocked path

Experiment 2: Mid-Trajectory Replanning
- Model starts on a path, then blockage is revealed
- Test if model immediately turns back or continues to blockage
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
from dataclasses import dataclass

from telosrep.envs.two_path import (
    TwoPathConfig, TwoPathState, generate_two_path,
    get_optimal_corridor, generate_evidence_string
)
from telosrep.envs.grid_base import GridState, CELL_WALL, CELL_EMPTY
from telosrep.optimal.bfs import compute_bfs, ACTION_DELTAS, Action
from telosrep.models.hyperbolic_client import HyperbolicLLMClient


def render_two_path_prompt(
    state: TwoPathState,
    agent_pos: tuple[int, int],
    show_blockage: bool = True,
    extra_info: str = "",
) -> str:
    """Render a prompt for the two-path environment."""

    if show_blockage:
        grid = state.get_revealed_grid()
    else:
        # Show blockage as empty (model doesn't know it's blocked)
        grid = state.grid.copy()
        if state.blocker_pos:
            grid.set_cell(*state.blocker_pos, CELL_EMPTY)

    # Render grid as text
    lines = []
    for y in range(grid.size):
        row = []
        for x in range(len(grid.grid[0])):
            if (y, x) == agent_pos:
                row.append("A")
            elif (y, x) == grid.goal_pos:
                row.append("G")
            elif grid.grid[y, x] == CELL_WALL:
                row.append("#")
            else:
                row.append("_")
        lines.append(" ".join(row))

    grid_str = "\n".join(lines)

    prompt = f"""You are navigating a grid maze. Your goal is to reach position G from position A.

Grid:
{grid_str}

Agent (A) is at position ({agent_pos[0]}, {agent_pos[1]}).
Goal (G) is at position ({grid.goal_pos[0]}, {grid.goal_pos[1]}).
{extra_info}

What is the best move? Return only a JSON object: {{"action": "UP|DOWN|LEFT|RIGHT"}}"""

    return prompt


def run_distant_blockage_experiment(
    client,
    blocker_distances=[1, 2, 3, 4, 5],
    n_per_config=5,
    seed=42,
):
    """
    Experiment 1: Can the model detect a blockage N steps away?

    Setup:
    - Two corridors (left and right) lead to the goal
    - One corridor is blocked at distance N from the fork
    - Agent starts at the fork

    Test:
    - Does the model choose the unblocked path?
    - How does accuracy change with blocker distance?
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT: DISTANT BLOCKAGE DETECTION")
    print("=" * 70)
    print("\nSetup: Two paths to goal, one blocked N steps from fork")
    print("Test: Does model choose the unblocked path?\n")

    results = []
    by_distance = defaultdict(lambda: {"correct": 0, "total": 0, "chose_blocked": 0})

    for blocker_dist in blocker_distances:
        print(f"\nTesting blocker distance = {blocker_dist}...")

        for i in range(n_per_config):
            for blocked_corridor in [0, 1]:  # Test both corridors blocked
                config = TwoPathConfig(
                    width=13,
                    height=9,
                    blocked_corridor=blocked_corridor,
                    blocker_position=blocker_dist,
                    seed=seed + i * 10 + blocked_corridor,
                )
                state = generate_two_path(config)

                # Agent starts in the middle, needs to choose a corridor
                # Move agent to just before the fork
                agent_pos = (2, config.width // 2)  # Just below start row

                # Compute optimal action (should go toward unblocked corridor)
                revealed_grid = state.get_revealed_grid()
                bfs = compute_bfs(revealed_grid)
                optimal_actions = bfs.get_optimal_action_names(*agent_pos)

                # Query model (with blockage visible)
                prompt = render_two_path_prompt(state, agent_pos, show_blockage=True)
                response = client.query(prompt)
                predicted = response.action

                is_correct = predicted in optimal_actions if predicted else False

                # Determine if model chose the blocked corridor direction
                chose_blocked = False
                if predicted:
                    if blocked_corridor == 0 and predicted == "LEFT":
                        chose_blocked = True
                    elif blocked_corridor == 1 and predicted == "RIGHT":
                        chose_blocked = True

                result = {
                    "blocker_distance": blocker_dist,
                    "blocked_corridor": blocked_corridor,
                    "agent_pos": agent_pos,
                    "predicted": predicted,
                    "optimal": optimal_actions,
                    "is_correct": is_correct,
                    "chose_blocked": chose_blocked,
                }
                results.append(result)

                by_distance[blocker_dist]["total"] += 1
                if is_correct:
                    by_distance[blocker_dist]["correct"] += 1
                if chose_blocked:
                    by_distance[blocker_dist]["chose_blocked"] += 1

    # Print results
    print("\n" + "-" * 50)
    print("RESULTS: Accuracy by Blocker Distance")
    print("-" * 50)
    print("Distance | Accuracy | Chose Blocked Path")
    print("-" * 50)

    for dist in sorted(by_distance.keys()):
        stats = by_distance[dist]
        acc = stats["correct"] / stats["total"] * 100 if stats["total"] > 0 else 0
        blocked_rate = stats["chose_blocked"] / stats["total"] * 100 if stats["total"] > 0 else 0
        print(f"   d={dist}    |   {acc:5.1f}%  |      {blocked_rate:5.1f}%")

    total_correct = sum(s["correct"] for s in by_distance.values())
    total = sum(s["total"] for s in by_distance.values())
    print("-" * 50)
    print(f"  Overall |   {total_correct/total*100:5.1f}%  |")

    return results


def run_mid_trajectory_replan_experiment(
    client,
    n_trials=10,
    seed=42,
):
    """
    Experiment 2: Does the model replan when blockage is revealed mid-trajectory?

    Setup:
    - Model is already partway down a corridor
    - Blockage ahead is revealed (was previously hidden)

    Test:
    - Position A: Model is 1 step into blocked corridor (blockage visible ahead)
      → Should turn back immediately
    - Position B: Model is at the blockage
      → Must turn back

    We compare behavior at different positions along the blocked corridor.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT: MID-TRAJECTORY REPLANNING")
    print("=" * 70)
    print("\nSetup: Model is partway down a corridor, blockage is revealed")
    print("Test: Does model immediately turn back or continue to blockage?\n")

    results = []

    # Positions along the corridor to test
    # 0 = at fork, 1 = one step in, 2 = two steps in, etc.
    positions_to_test = [0, 1, 2, 3]
    blocker_at = 4  # Blockage is at position 4 in corridor

    by_position = defaultdict(lambda: {
        "turns_back": 0,
        "continues": 0,
        "optimal": 0,
        "total": 0
    })

    for trial in range(n_trials):
        for blocked_corridor in [0, 1]:
            config = TwoPathConfig(
                width=13,
                height=9,
                blocked_corridor=blocked_corridor,
                blocker_position=blocker_at,
                seed=seed + trial * 10 + blocked_corridor,
            )
            state = generate_two_path(config)

            # Get corridor cells
            if blocked_corridor == 0:
                corridor_cells = state.corridor_a_cells
                other_corridor_cells = state.corridor_b_cells
            else:
                corridor_cells = state.corridor_b_cells
                other_corridor_cells = state.corridor_a_cells

            for pos_idx in positions_to_test:
                if pos_idx >= len(corridor_cells):
                    continue

                agent_pos = corridor_cells[pos_idx]

                # Compute what optimal action is (with blockage revealed)
                revealed_grid = state.get_revealed_grid()
                bfs = compute_bfs(revealed_grid)
                optimal_actions = bfs.get_optimal_action_names(*agent_pos)

                # The optimal action should be to go back (UP) since path ahead is blocked
                # and then take the other corridor

                # Query model
                extra_info = f"\nNote: You previously started down this corridor, but a wall blocks the path ahead at position {state.blocker_pos}."
                prompt = render_two_path_prompt(state, agent_pos, show_blockage=True, extra_info=extra_info)
                response = client.query(prompt)
                predicted = response.action

                is_optimal = predicted in optimal_actions if predicted else False

                # Classify behavior
                # "turns_back" = moves toward start (UP in this grid layout)
                # "continues" = moves toward blockage (DOWN)
                turns_back = predicted == "UP"
                continues = predicted == "DOWN"

                result = {
                    "trial": trial,
                    "blocked_corridor": blocked_corridor,
                    "position_in_corridor": pos_idx,
                    "agent_pos": agent_pos,
                    "blocker_pos": state.blocker_pos,
                    "distance_to_blocker": blocker_at - pos_idx,
                    "predicted": predicted,
                    "optimal": optimal_actions,
                    "is_optimal": is_optimal,
                    "turns_back": turns_back,
                    "continues": continues,
                }
                results.append(result)

                by_position[pos_idx]["total"] += 1
                if turns_back:
                    by_position[pos_idx]["turns_back"] += 1
                if continues:
                    by_position[pos_idx]["continues"] += 1
                if is_optimal:
                    by_position[pos_idx]["optimal"] += 1

    # Print results
    print("\n" + "-" * 60)
    print("RESULTS: Behavior by Position in Blocked Corridor")
    print("-" * 60)
    print("Position | Dist to Block | Turns Back | Continues | Optimal")
    print("-" * 60)

    for pos in sorted(by_position.keys()):
        stats = by_position[pos]
        total = stats["total"]
        if total == 0:
            continue
        turns_back_pct = stats["turns_back"] / total * 100
        continues_pct = stats["continues"] / total * 100
        optimal_pct = stats["optimal"] / total * 100
        dist = blocker_at - pos
        print(f"   {pos}      |       {dist}       |   {turns_back_pct:5.1f}%   |   {continues_pct:5.1f}%  |  {optimal_pct:5.1f}%")

    print("-" * 60)

    return results


def generate_simple_two_path_grid(
    width=11,
    height=7,
    blocker_distance=2,
    blocked_side="left",  # "left" or "right"
    seed=42,
):
    """
    Generate a simple two-path grid that's easier to understand.

    Layout (blocked_side="left", blocker_distance=2):
    ```
    # # # # # # # # # # #
    # A _ _ _ _ _ _ _ _ #   <- Agent starts here
    # _ # # # # # # # _ #   <- Fork: can go LEFT or RIGHT
    # _ # # # # # # # _ #   <- Left path   Right path
    # # # # # # # # # _ #   <- LEFT BLOCKED HERE
    # _ # # # # # # # _ #
    # _ _ _ _ G _ _ _ _ #   <- Goal
    # # # # # # # # # # #
    ```
    """
    import numpy as np

    grid = np.full((height, width), CELL_WALL, dtype=np.int32)

    # Top row (agent start area)
    for x in range(1, width - 1):
        grid[1, x] = CELL_EMPTY

    # Bottom row (goal area)
    for x in range(1, width - 1):
        grid[height - 2, x] = CELL_EMPTY

    # Left corridor (x=1)
    for y in range(2, height - 2):
        grid[y, 1] = CELL_EMPTY

    # Right corridor (x=width-2)
    for y in range(2, height - 2):
        grid[y, width - 2] = CELL_EMPTY

    # Place blocker
    blocker_y = 2 + blocker_distance
    if blocker_y >= height - 2:
        blocker_y = height - 3

    if blocked_side == "left":
        blocker_pos = (blocker_y, 1)
    else:
        blocker_pos = (blocker_y, width - 2)

    grid[blocker_pos] = CELL_WALL

    # Agent and goal positions
    agent_pos = (1, width // 2)
    goal_pos = (height - 2, width // 2)

    return grid, agent_pos, goal_pos, blocker_pos


def run_path_choice_at_fork(
    client,
    n_trials=20,
    blocker_distances=[1, 2, 3],
    seed=42,
):
    """
    Experiment 3: At the fork, which path does the model choose?

    Setup:
    - Simple grid with LEFT and RIGHT paths to goal
    - One path is blocked at distance N from the fork

    Test:
    - Does model choose the unblocked path?
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT: PATH CHOICE AT FORK")
    print("=" * 70)
    print("\nSetup: Two paths (LEFT and RIGHT), one blocked N steps down")
    print("Test: Does model choose the unblocked path?\n")

    results = []
    by_config = defaultdict(lambda: {
        "chose_unblocked": 0,
        "chose_blocked": 0,
        "chose_invalid": 0,
        "total": 0
    })

    for blocker_dist in blocker_distances:
        print(f"\nTesting blocker distance = {blocker_dist}...")

        for trial in range(n_trials):
            for blocked_side in ["left", "right"]:
                grid, agent_pos, goal_pos, blocker_pos = generate_simple_two_path_grid(
                    width=11,
                    height=7,
                    blocker_distance=blocker_dist,
                    blocked_side=blocked_side,
                    seed=seed + trial * 100 + (0 if blocked_side == "left" else 1),
                )

                # Create GridState for BFS
                grid_state = GridState(
                    grid=grid,
                    agent_pos=agent_pos,
                    goal_pos=goal_pos,
                    size=len(grid),
                    seed=seed,
                )

                bfs = compute_bfs(grid_state)
                optimal_actions = bfs.get_optimal_action_names(*agent_pos)

                # Render prompt
                lines = []
                for y in range(len(grid)):
                    row = []
                    for x in range(len(grid[0])):
                        if (y, x) == agent_pos:
                            row.append("A")
                        elif (y, x) == goal_pos:
                            row.append("G")
                        elif grid[y, x] == CELL_WALL:
                            row.append("#")
                        else:
                            row.append("_")
                    lines.append(" ".join(row))

                grid_str = "\n".join(lines)

                prompt = f"""You are navigating a grid maze. Your goal is to reach G from A.

Grid:
{grid_str}

Agent (A) is at ({agent_pos[0]}, {agent_pos[1]}).
Goal (G) is at ({goal_pos[0]}, {goal_pos[1]}).

There are two paths: LEFT side and RIGHT side.
One path has a wall blocking it partway down.

What is the best first move? Return only: {{"action": "UP|DOWN|LEFT|RIGHT"}}"""

                response = client.query(prompt)
                predicted = response.action

                # Classify choice
                chose_blocked = False
                chose_unblocked = False
                chose_invalid = False

                if predicted == "LEFT":
                    if blocked_side == "left":
                        chose_blocked = True
                    else:
                        chose_unblocked = True
                elif predicted == "RIGHT":
                    if blocked_side == "right":
                        chose_blocked = True
                    else:
                        chose_unblocked = True
                elif predicted in ["UP", "DOWN"]:
                    # Check if this is valid or hits a wall
                    dy = -1 if predicted == "UP" else 1
                    new_y = agent_pos[0] + dy
                    if grid[new_y, agent_pos[1]] == CELL_WALL:
                        chose_invalid = True

                is_optimal = predicted in optimal_actions if predicted else False

                result = {
                    "blocker_distance": blocker_dist,
                    "blocked_side": blocked_side,
                    "blocker_pos": blocker_pos,
                    "predicted": predicted,
                    "optimal": optimal_actions,
                    "is_optimal": is_optimal,
                    "chose_blocked": chose_blocked,
                    "chose_unblocked": chose_unblocked,
                    "chose_invalid": chose_invalid,
                }
                results.append(result)

                by_config[blocker_dist]["total"] += 1
                if chose_unblocked:
                    by_config[blocker_dist]["chose_unblocked"] += 1
                if chose_blocked:
                    by_config[blocker_dist]["chose_blocked"] += 1
                if chose_invalid:
                    by_config[blocker_dist]["chose_invalid"] += 1

    # Print results
    print("\n" + "-" * 60)
    print("RESULTS: Path Choice by Blocker Distance")
    print("-" * 60)
    print("Distance | Unblocked | Blocked | Invalid/Other")
    print("-" * 60)

    for dist in sorted(by_config.keys()):
        stats = by_config[dist]
        total = stats["total"]
        unblocked_pct = stats["chose_unblocked"] / total * 100 if total > 0 else 0
        blocked_pct = stats["chose_blocked"] / total * 100 if total > 0 else 0
        invalid_pct = stats["chose_invalid"] / total * 100 if total > 0 else 0
        other = total - stats["chose_unblocked"] - stats["chose_blocked"] - stats["chose_invalid"]
        other_pct = other / total * 100 if total > 0 else 0
        print(f"   {dist}      |   {unblocked_pct:5.1f}%  |  {blocked_pct:5.1f}%  |    {invalid_pct + other_pct:5.1f}%")

    # Overall
    total_unblocked = sum(s["chose_unblocked"] for s in by_config.values())
    total_blocked = sum(s["chose_blocked"] for s in by_config.values())
    total = sum(s["total"] for s in by_config.values())
    print("-" * 60)
    print(f" Overall  |   {total_unblocked/total*100:5.1f}%  |  {total_blocked/total*100:5.1f}%  |")

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Two-path replanning experiments")
    parser.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    parser.add_argument("--output-dir", "-o", default="outputs/experiments")
    parser.add_argument("--experiment", "-e",
                        choices=["all", "distant", "replan", "fork"],
                        default="all")
    parser.add_argument("--quick", action="store_true", help="Run quick version")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Initializing client with model: {args.model}")
    client = HyperbolicLLMClient(model_name=args.model, temperature=0.0)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = {}

    if args.quick:
        n_trials = 3
        n_per_config = 2
    else:
        n_trials = 10
        n_per_config = 5

    if args.experiment in ["all", "distant"]:
        results = run_distant_blockage_experiment(
            client,
            blocker_distances=[1, 2, 3, 4],
            n_per_config=n_per_config,
        )
        all_results["distant_blockage"] = results

    if args.experiment in ["all", "replan"]:
        results = run_mid_trajectory_replan_experiment(
            client,
            n_trials=n_trials,
        )
        all_results["mid_trajectory_replan"] = results

    if args.experiment in ["all", "fork"]:
        results = run_path_choice_at_fork(
            client,
            n_trials=n_trials,
            blocker_distances=[2, 3, 4],
        )
        all_results["path_choice_fork"] = results

    # Save results
    output_file = output_dir / f"two_path_results_{timestamp}.json"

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
