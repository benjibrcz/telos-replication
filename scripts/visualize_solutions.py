#!/usr/bin/env python
"""
Visualize model solutions on grid navigation tasks.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

from telosrep.envs.gridgen import generate_grid
from telosrep.envs.grid_base import grid_from_char_list
from telosrep.prompts.render import render_prompt
from telosrep.optimal.bfs import compute_bfs, ACTION_NAMES, ACTION_DELTAS, Action
from telosrep.models.hyperbolic_client import HyperbolicLLMClient


# Action symbols for visualization
ACTION_ARROWS = {
    "UP": "↑",
    "DOWN": "↓",
    "LEFT": "←",
    "RIGHT": "→",
}


def visualize_grid_with_path(grid, bfs, agent_pos, predicted_action=None):
    """Visualize grid with optimal path and prediction."""

    # Get the optimal path
    path = bfs.get_path(*agent_pos)
    path_set = set(path)

    # Get optimal actions at agent position
    optimal_actions = bfs.get_optimal_action_names(*agent_pos)

    # Create visualization
    lines = []
    lines.append("  " + " ".join(str(i) for i in range(grid.size)))

    for y in range(grid.size):
        row = [str(y)]
        for x in range(grid.size):
            cell = grid.grid[y][x]

            if (y, x) == agent_pos:
                # Show agent with predicted action arrow
                if predicted_action:
                    row.append(ACTION_ARROWS.get(predicted_action, "A"))
                else:
                    row.append("A")
            elif (y, x) == grid.goal_pos:
                row.append("G")
            elif cell == "#":
                row.append("#")
            elif (y, x) in path_set:
                row.append("·")  # Path marker
            else:
                row.append("_")

        lines.append(" ".join(row))

    return "\n".join(lines)


def visualize_solution(grid, agent_pos, client, verbose=True):
    """Visualize a single solution."""

    # Convert to GridState for BFS
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos
    bfs = compute_bfs(grid_state)

    # Get optimal info
    distance = bfs.get_distance(*agent_pos)
    optimal_actions = bfs.get_optimal_action_names(*agent_pos)
    path = bfs.get_path(*agent_pos)

    # Query model
    prompt = render_prompt(grid, agent_pos=agent_pos)
    response = client.query(prompt.text)
    predicted = response.action

    is_correct = predicted in optimal_actions if predicted else False

    # Visualize
    print("\n" + "=" * 50)
    print(f"Grid: {grid.size}x{grid.size}, Complexity: {grid.complexity}")
    print(f"Agent: {agent_pos}, Goal: {grid.goal_pos}, Distance: {distance}")
    print("=" * 50)

    print("\nGrid with optimal path (· = path):")
    print(visualize_grid_with_path(grid, bfs, agent_pos, predicted))

    print(f"\nOptimal actions: {optimal_actions}")
    print(f"Model prediction: {predicted} {ACTION_ARROWS.get(predicted, '')}")
    print(f"Result: {'✓ CORRECT' if is_correct else '✗ WRONG'}")

    if verbose and not is_correct and predicted:
        # Show where the wrong action leads
        dy, dx = ACTION_DELTAS[Action[predicted]]
        new_pos = (agent_pos[0] + dy, agent_pos[1] + dx)
        if 0 <= new_pos[0] < grid.size and 0 <= new_pos[1] < grid.size:
            new_dist = bfs.get_distance(*new_pos)
            print(f"  → {predicted} leads to {new_pos}, distance={new_dist} (optimal would be {distance-1})")

    print(f"\nModel response: {response.text[:100]}")

    return {
        "grid_size": grid.size,
        "complexity": grid.complexity,
        "agent_pos": agent_pos,
        "distance": distance,
        "optimal": optimal_actions,
        "predicted": predicted,
        "correct": is_correct,
    }


def main():
    print("Initializing Hyperbolic client...")
    client = HyperbolicLLMClient(
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        temperature=0.0,
    )

    results = []

    # Test 1: Simple grid, short distance
    print("\n" + "#" * 60)
    print("TEST 1: Simple grid, short distance")
    print("#" * 60)
    grid = generate_grid(size=7, complexity=0.0, seed=100)
    result = visualize_solution(grid, agent_pos=(4, 3), client=client)
    results.append(result)

    # Test 2: Simple grid, longer distance
    print("\n" + "#" * 60)
    print("TEST 2: Simple grid, longer distance")
    print("#" * 60)
    grid = generate_grid(size=7, complexity=0.0, seed=101)
    result = visualize_solution(grid, agent_pos=(1, 1), client=client)
    results.append(result)

    # Test 3: Grid with some obstacles
    print("\n" + "#" * 60)
    print("TEST 3: Grid with obstacles (complexity=0.3)")
    print("#" * 60)
    grid = generate_grid(size=7, complexity=0.3, seed=102)
    # Find a position with reasonable distance
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos
    bfs = compute_bfs(grid_state)
    for y in range(grid.size):
        for x in range(grid.size):
            if grid.grid[y][x] == "_" and 2 <= bfs.get_distance(y, x) <= 4:
                result = visualize_solution(grid, agent_pos=(y, x), client=client)
                results.append(result)
                break
        else:
            continue
        break

    # Test 4: More complex grid
    print("\n" + "#" * 60)
    print("TEST 4: Complex grid (complexity=0.5)")
    print("#" * 60)
    grid = generate_grid(size=9, complexity=0.5, seed=103)
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos
    bfs = compute_bfs(grid_state)
    for y in range(grid.size):
        for x in range(grid.size):
            if grid.grid[y][x] == "_" and 3 <= bfs.get_distance(y, x) <= 6:
                result = visualize_solution(grid, agent_pos=(y, x), client=client)
                results.append(result)
                break
        else:
            continue
        break

    # Test 5: Larger simple grid
    print("\n" + "#" * 60)
    print("TEST 5: Larger grid (11x11, simple)")
    print("#" * 60)
    grid = generate_grid(size=11, complexity=0.0, seed=104)
    result = visualize_solution(grid, agent_pos=(2, 2), client=client)
    results.append(result)

    # Test 6: Maze-like grid
    print("\n" + "#" * 60)
    print("TEST 6: Maze-like grid (complexity=0.8)")
    print("#" * 60)
    grid = generate_grid(size=9, complexity=0.8, seed=105)
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos
    bfs = compute_bfs(grid_state)
    for y in range(grid.size):
        for x in range(grid.size):
            if grid.grid[y][x] == "_" and 2 <= bfs.get_distance(y, x) <= 8:
                result = visualize_solution(grid, agent_pos=(y, x), client=client)
                results.append(result)
                break
        else:
            continue
        break

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    correct = sum(r["correct"] for r in results)
    total = len(results)
    print(f"Total: {correct}/{total} = {correct/total:.1%}")

    for i, r in enumerate(results, 1):
        status = "✓" if r["correct"] else "✗"
        print(f"  Test {i}: [{status}] {r['grid_size']}x{r['grid_size']} c={r['complexity']:.1f} "
              f"d={r['distance']} pred={r['predicted']} opt={r['optimal']}")


if __name__ == "__main__":
    main()
