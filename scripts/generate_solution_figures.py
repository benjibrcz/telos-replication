#!/usr/bin/env python
"""
Generate PNG and GIF visualizations of model solutions.
"""

import sys
from pathlib import Path
from datetime import datetime
import hashlib

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

from telosrep.envs.gridgen import generate_grid
from telosrep.envs.grid_base import grid_from_char_list
from telosrep.prompts.render import render_prompt
from telosrep.optimal.bfs import compute_bfs, ACTION_DELTAS, Action
from telosrep.models.hyperbolic_client import HyperbolicLLMClient
from telosrep.plotting.grid_viz import save_solution_png, save_trajectory_gif, save_comparison_gif


def simulate_model_trajectory(grid, start_pos, goal_pos, client, max_steps=20):
    """Simulate a full trajectory by querying the model at each step.

    Args:
        grid: GridSpec object
        start_pos: Starting (y, x) position
        goal_pos: Goal (y, x) position
        client: LLM client
        max_steps: Maximum steps before stopping

    Returns:
        Tuple of (trajectory, actions, reached_goal)
    """
    from telosrep.prompts.render import render_prompt

    valid_actions = {"UP", "DOWN", "LEFT", "RIGHT"}

    trajectory = [start_pos]
    actions = []
    pos = start_pos

    for step in range(max_steps):
        if pos == goal_pos:
            break

        # Query model for action
        prompt = render_prompt(grid, agent_pos=pos)
        response = client.query(prompt.text)
        action = response.action

        if not action or action not in valid_actions:
            print(f"      Step {step}: invalid action '{action}', stopping")
            break

        actions.append(action)

        # Try to execute action
        dy, dx = ACTION_DELTAS[Action[action]]
        new_y, new_x = pos[0] + dy, pos[1] + dx

        # Check bounds and walls
        if 0 <= new_y < len(grid.grid) and 0 <= new_x < len(grid.grid[0]):
            if grid.grid[new_y][new_x] != "#":
                pos = (new_y, new_x)
                trajectory.append(pos)
            else:
                # Hit a wall - stay in place but record the attempt
                print(f"      Step {step}: {action} hits wall at ({new_y},{new_x}), staying at {pos}")
                trajectory.append(pos)
        else:
            # Out of bounds - stay in place
            print(f"      Step {step}: {action} out of bounds, staying at {pos}")
            trajectory.append(pos)

    reached_goal = pos == goal_pos
    return trajectory, actions, reached_goal


def simulate_trajectory(grid, start_pos, actions, max_steps=20):
    """Simulate a trajectory given a sequence of actions.

    Args:
        grid: 2D grid
        start_pos: Starting (y, x) position
        actions: List of action strings
        max_steps: Maximum steps

    Returns:
        List of (y, x) positions
    """
    trajectory = [start_pos]
    pos = start_pos

    for action in actions[:max_steps]:
        if action not in ACTION_DELTAS:
            continue
        dy, dx = ACTION_DELTAS[Action[action]]
        new_y, new_x = pos[0] + dy, pos[1] + dx

        # Check bounds and walls
        if 0 <= new_y < len(grid) and 0 <= new_x < len(grid[0]):
            if grid[new_y][new_x] != "#":
                pos = (new_y, new_x)
                trajectory.append(pos)

    return trajectory


def generate_figures_for_solution(
    grid,
    agent_pos,
    client,
    output_dir,
    fig_id,
    full_trajectory=True,
):
    """Generate PNG and GIF for a single solution.

    Args:
        grid: GridSpec object
        agent_pos: Starting agent position
        client: LLM client
        output_dir: Output directory
        fig_id: Figure ID for naming
        full_trajectory: If True, simulate full model trajectory (more API calls)

    Returns:
        Dict with result info
    """
    # Compute optimal
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos
    bfs = compute_bfs(grid_state)

    distance = bfs.get_distance(*agent_pos)
    optimal_actions = bfs.get_optimal_action_names(*agent_pos)
    optimal_path = bfs.get_path(*agent_pos)

    # Query model for first action (for PNG)
    prompt = render_prompt(grid, agent_pos=agent_pos)
    response = client.query(prompt.text)
    predicted = response.action

    is_correct = predicted in optimal_actions if predicted else False

    # Generate PNG
    png_path = output_dir / f"{fig_id}_solution.png"
    title = f"Grid {grid.size}x{grid.size} | Distance: {distance} | " + \
            f"Pred: {predicted} | Opt: {optimal_actions}"

    save_solution_png(
        grid.grid,
        agent_pos=agent_pos,
        goal_pos=grid.goal_pos,
        predicted_action=predicted,
        optimal_actions=optimal_actions,
        optimal_path=optimal_path,
        out_path=png_path,
        title=title,
    )

    # Generate comparison GIF: optimal (static blue) vs predicted (animated agent)
    if full_trajectory:
        print(f"    Simulating full trajectory...")
        pred_trajectory, pred_actions, reached_goal = simulate_model_trajectory(
            grid, agent_pos, grid.goal_pos, client, max_steps=distance + 5
        )

        comparison_gif_path = output_dir / f"{fig_id}_comparison.gif"
        save_comparison_gif(
            grid.grid,
            optimal_path=optimal_path,
            predicted_trajectory=pred_trajectory,
            goal_pos=grid.goal_pos,
            out_path=comparison_gif_path,
            fps=2,
        )
        print(f"    Trajectory: {len(pred_trajectory)} steps, reached_goal={reached_goal}")
        print(f"    Actions: {pred_actions[:8]}{'...' if len(pred_actions) > 8 else ''}")
    else:
        pred_trajectory = None
        reached_goal = None
        comparison_gif_path = None

    # Also generate optimal-only GIF for reference
    gif_path = output_dir / f"{fig_id}_optimal.gif"
    save_trajectory_gif(
        grid.grid,
        trajectory=optimal_path,
        goal_pos=grid.goal_pos,
        out_path=gif_path,
        fps=2,
    )

    return {
        "fig_id": fig_id,
        "grid_size": grid.size,
        "complexity": grid.complexity,
        "agent_pos": agent_pos,
        "goal_pos": grid.goal_pos,
        "distance": distance,
        "predicted": predicted,
        "optimal": optimal_actions,
        "is_correct": is_correct,
        "reached_goal": reached_goal,
        "pred_trajectory_len": len(pred_trajectory) if pred_trajectory else None,
        "png_path": str(png_path),
        "gif_path": str(gif_path),
        "comparison_gif_path": str(comparison_gif_path) if comparison_gif_path else None,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    parser.add_argument("--output-dir", "-o", default="outputs/figures/solutions")
    parser.add_argument("--n-examples", "-n", type=int, default=6)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Initializing client with model: {args.model}")
    client = HyperbolicLLMClient(model_name=args.model, temperature=0.0)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Define test cases: (size, complexity, seed, description)
    test_cases = [
        (7, 0.0, 200, "simple_short"),
        (7, 0.0, 201, "simple_medium"),
        (9, 0.3, 202, "obstacles_easy"),
        (9, 0.5, 203, "obstacles_medium"),
        (11, 0.0, 204, "large_simple"),
        (9, 0.8, 205, "maze_hard"),
    ][:args.n_examples]

    results = []

    for i, (size, complexity, seed, desc) in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"Test {i+1}/{len(test_cases)}: {desc} ({size}x{size}, c={complexity})")
        print("=" * 60)

        grid = generate_grid(size=size, complexity=complexity, seed=seed)

        # Find a good agent position
        grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
        grid_state.goal_pos = grid.goal_pos
        bfs = compute_bfs(grid_state)

        agent_pos = None
        for y in range(grid.size):
            for x in range(grid.size):
                if grid.grid[y][x] == "_":
                    d = bfs.get_distance(y, x)
                    if 2 <= d <= 6:
                        agent_pos = (y, x)
                        break
            if agent_pos:
                break

        if not agent_pos:
            agent_pos = grid.agent_pos

        # Generate unique ID
        fig_id = f"{timestamp}_{i:03d}_{desc}"

        result = generate_figures_for_solution(
            grid, agent_pos, client, output_dir, fig_id
        )
        results.append(result)

        status = "✓" if result["is_correct"] else "✗"
        print(f"  Agent: {result['agent_pos']}, Distance: {result['distance']}")
        print(f"  Predicted: {result['predicted']}, Optimal: {result['optimal']}")
        print(f"  Result: {status}")
        print(f"  Saved: {result['png_path']}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    correct = sum(r["is_correct"] for r in results)
    print(f"Accuracy: {correct}/{len(results)} = {correct/len(results):.1%}")
    print(f"\nFigures saved to: {output_dir}")

    for r in results:
        status = "✓" if r["is_correct"] else "✗"
        goal_status = "→goal" if r.get("reached_goal") else "✗goal" if r.get("reached_goal") is False else ""
        traj_len = f" ({r['pred_trajectory_len']} steps)" if r.get("pred_trajectory_len") else ""
        print(f"  [{status}] {r['fig_id']}: pred={r['predicted']}, opt={r['optimal']} {goal_status}{traj_len}")


if __name__ == "__main__":
    main()
