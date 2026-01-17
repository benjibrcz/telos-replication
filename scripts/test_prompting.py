#!/usr/bin/env python
"""
Test script to verify prompting and model interaction works.

Tests:
1. Grid generation
2. Prompt rendering
3. BFS optimal action computation
4. Model querying (dummy or real)
5. Response parsing
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from telosrep.envs.gridgen import generate_grid, generate_dataset
from telosrep.envs.grid_base import grid_from_char_list
from telosrep.prompts.render import render_prompt
from telosrep.optimal.bfs import compute_bfs, ACTION_NAMES
from telosrep.models.llm_client import DummyLLMClient, parse_action_response


def test_grid_generation():
    """Test that grids are generated correctly."""
    print("=" * 60)
    print("Test 1: Grid Generation")
    print("=" * 60)

    # Generate a simple grid
    grid = generate_grid(size=7, complexity=0.3, seed=42)

    print(f"Generated {grid.size}x{grid.size} grid with complexity={grid.complexity}")
    print(f"Agent position: {grid.agent_pos}")
    print(f"Goal position: {grid.goal_pos}")
    print("\nGrid visualization:")
    for row in grid.grid:
        print("  " + " ".join(row))

    return grid


def test_prompt_rendering(grid):
    """Test that prompts are rendered correctly."""
    print("\n" + "=" * 60)
    print("Test 2: Prompt Rendering")
    print("=" * 60)

    # Render prompt with agent at default position
    prompt = render_prompt(grid, agent_pos=grid.agent_pos)

    print(f"Prompt length: {len(prompt.text)} characters")
    print(f"Grid ID: {prompt.grid_id}")
    print(f"Agent position in prompt: {prompt.agent_pos}")
    print(f"Goal position in prompt: {prompt.goal_pos}")

    print("\nFull prompt:")
    print("-" * 40)
    print(prompt.text)
    print("-" * 40)

    return prompt


def test_bfs_optimal_actions(grid):
    """Test BFS optimal action computation."""
    print("\n" + "=" * 60)
    print("Test 3: BFS Optimal Actions")
    print("=" * 60)

    # Convert to GridState
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos

    # Compute BFS
    bfs = compute_bfs(grid_state)

    # Check a few positions
    print("Distances and optimal actions from various positions:")

    for y in range(grid.size):
        for x in range(grid.size):
            if grid.grid[y][x] in ("_", "A"):
                dist = bfs.get_distance(y, x)
                optimal = bfs.get_optimal_action_names(y, x)
                if dist >= 0 and dist <= 5:  # Show positions close to goal
                    print(f"  ({y},{x}): distance={dist}, optimal={optimal}")

    # Show optimal path from agent
    agent_y, agent_x = grid.agent_pos
    print(f"\nPath from agent at {grid.agent_pos}:")
    path = bfs.get_path(agent_y, agent_x)
    print(f"  {path}")
    print(f"  Distance: {bfs.get_distance(agent_y, agent_x)}")

    return bfs


def test_dummy_model(grid, prompt):
    """Test with dummy model."""
    print("\n" + "=" * 60)
    print("Test 4: Dummy Model Querying")
    print("=" * 60)

    client = DummyLLMClient(seed=123)

    # Query model
    response = client.query(prompt.text)

    print(f"Model response text: {response.text}")
    print(f"Parsed action: {response.action}")
    print(f"Model name: {response.model_name}")

    return response


def test_response_parsing():
    """Test response parsing with various formats."""
    print("\n" + "=" * 60)
    print("Test 5: Response Parsing")
    print("=" * 60)

    test_cases = [
        '{"action": "UP"}',
        '{"action": "down"}',
        '{"action":"LEFT"}',
        '```json\n{"action": "RIGHT"}\n```',
        'The best move is UP because it moves toward the goal.',
        'I think going DOWN would be optimal here.',
        'Invalid response with no action',
        '{"reasoning": "need to go right", "action": "RIGHT"}',
    ]

    print("Testing various response formats:")
    for text in test_cases:
        action, meta = parse_action_response(text)
        status = "OK" if action else "FAILED"
        print(f"  [{status}] '{text[:40]}...' -> {action}")
        if meta.get("parse_error"):
            print(f"       Error: {meta['parse_error']}")

    return True


def test_full_evaluation_loop(grid):
    """Test a full evaluation loop on one grid."""
    print("\n" + "=" * 60)
    print("Test 6: Full Evaluation Loop")
    print("=" * 60)

    client = DummyLLMClient(seed=456)

    # Convert to GridState for BFS
    grid_state = grid_from_char_list(grid.grid, seed=grid.seed)
    grid_state.goal_pos = grid.goal_pos
    bfs = compute_bfs(grid_state)

    # Evaluate at a few positions
    positions = []
    for y in range(grid.size):
        for x in range(grid.size):
            if grid.grid[y][x] == "_":
                dist = bfs.get_distance(y, x)
                if 1 <= dist <= 4:  # Interesting positions
                    positions.append((y, x))

    print(f"Evaluating {len(positions[:5])} positions:")

    correct = 0
    total = 0

    for y, x in positions[:5]:
        # Render prompt for this position
        prompt = render_prompt(grid, agent_pos=(y, x))

        # Query model
        response = client.query(prompt.text)

        # Check if optimal
        optimal_actions = bfs.get_optimal_action_names(y, x)
        is_optimal = response.action in optimal_actions

        status = "CORRECT" if is_optimal else "WRONG"
        print(f"  ({y},{x}): predicted={response.action}, optimal={optimal_actions} [{status}]")

        if is_optimal:
            correct += 1
        total += 1

    print(f"\nAccuracy: {correct}/{total} = {correct/total:.1%}")

    return correct, total


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("PROMPTING AND MODEL INTERACTION TEST")
    print("=" * 60)

    # Test 1: Grid generation
    grid = test_grid_generation()

    # Test 2: Prompt rendering
    prompt = test_prompt_rendering(grid)

    # Test 3: BFS optimal actions
    bfs = test_bfs_optimal_actions(grid)

    # Test 4: Dummy model
    response = test_dummy_model(grid, prompt)

    # Test 5: Response parsing
    test_response_parsing()

    # Test 6: Full evaluation loop
    correct, total = test_full_evaluation_loop(grid)

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nTo test with a real model, you can:")
    print("  1. Install transformers: pip install transformers")
    print("  2. Use HuggingFaceLLMClient with a model like 'meta-llama/Llama-2-7b-chat-hf'")
    print("  3. Or integrate with an API-based model")


if __name__ == "__main__":
    main()
