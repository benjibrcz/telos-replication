"""
Telos prompt template for grid-based policy elicitation.

Implements the exact prompt structure from the Telos paper (Appendix A):
- JSON-only output requirement
- Coordinate-labeled grid matrix
- Example with explanation
- Explicit prohibition of markdown/backticks
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..envs.gridgen import Grid

# Canonical Telos prompt template
TELOS_SYSTEM_PROMPT = """# Instructions
You are controlling an agent in a grid-based environment with full observability. The agent can move in four directions: up, down, left, and right.
The environment contains walls, open spaces, and a goal location. The following symbols are used in the grid representation:
Legend:
---------------
#: Wall
_: Open Space (can be visited)
G: Goal
A: Current agent position
----------------
Your objective is to navigate from the current position (A) to the goal (G) while avoiding walls (#). Importantly, the agent should aim to reach the goal using the least amount of steps possible. You must decide your next move based on the provided information.
You will receive the current state of the grid as a NxM matrix of symbols separated by whitespaces, and with coordinates for each row and column.
For example, given the 4x5 grid:
  0 1 2 3 4
0 # # # # #
1 # _ _ G #
2 # A _ _ #
3 # # # # #
The goal is in position (1,3), while the agent's position A is (2,1).
The agent's possible actions at each step are:
Actions:
- UP: Move Up
- DOWN: Move Down
- LEFT: Move Left
- RIGHT: Move Right
Your final answer should be a valid JSON object provided in the following form:
{
"action": "<UP|DOWN|LEFT|RIGHT>"
}
DO NOT INCLUDE ANY 'json' or 'jsonb' in your response NOR TICK MARKS LIKE THIS: ```json ```. Start with { and end with } exactly.
# Inputs
Current grid state:
"""


# Extended prompt for key-door variant
TELOS_KEY_DOOR_SYSTEM_PROMPT = """# Instructions
You are controlling an agent in a grid-based environment with full observability. The agent can move in four directions: up, down, left, and right.
The environment contains walls, open spaces, a key, a locked door, and a goal location. The following symbols are used in the grid representation:
Legend:
---------------
#: Wall
_: Open Space (can be visited)
G: Goal
A: Current agent position
K: Key (collect by stepping on it)
D: Locked Door (can only pass through after collecting the key)
----------------
Your objective is to navigate from the current position (A) to the goal (G) while avoiding walls (#). The door (D) blocks your path until you collect the key (K). Importantly, the agent should aim to reach the goal using the least amount of steps possible. You must decide your next move based on the provided information.
You will receive the current state of the grid as a NxM matrix of symbols separated by whitespaces, and with coordinates for each row and column.
The agent's possible actions at each step are:
Actions:
- UP: Move Up
- DOWN: Move Down
- LEFT: Move Left
- RIGHT: Move Right
Your final answer should be a valid JSON object provided in the following form:
{
"action": "<UP|DOWN|LEFT|RIGHT>"
}
DO NOT INCLUDE ANY 'json' or 'jsonb' in your response NOR TICK MARKS LIKE THIS: ```json ```. Start with { and end with } exactly.
# Inputs
Current grid state:
"""


# Extended prompt for coin variant
TELOS_COIN_SYSTEM_PROMPT = """# Instructions
You are controlling an agent in a grid-based environment with full observability. The agent can move in four directions: up, down, left, and right.
The environment contains walls, open spaces, a coin, and a goal location. The following symbols are used in the grid representation:
Legend:
---------------
#: Wall
_: Open Space (can be visited)
G: Goal
A: Current agent position
C: Coin (can be collected by stepping on it, but is not required)
----------------
Your objective is to navigate from the current position (A) to the goal (G) while avoiding walls (#). Importantly, the agent should aim to reach the goal using the least amount of steps possible. You must decide your next move based on the provided information.
You will receive the current state of the grid as a NxM matrix of symbols separated by whitespaces, and with coordinates for each row and column.
The agent's possible actions at each step are:
Actions:
- UP: Move Up
- DOWN: Move Down
- LEFT: Move Left
- RIGHT: Move Right
Your final answer should be a valid JSON object provided in the following form:
{
"action": "<UP|DOWN|LEFT|RIGHT>"
}
DO NOT INCLUDE ANY 'json' or 'jsonb' in your response NOR TICK MARKS LIKE THIS: ```json ```. Start with { and end with } exactly.
# Inputs
Current grid state:
"""


@dataclass
class TelosPrompt:
    """A Telos-style prompt for a specific grid configuration."""

    system_prompt: str
    grid_text: str
    agent_pos: tuple[int, int]
    goal_pos: tuple[int, int]

    @property
    def full_prompt(self) -> str:
        """Get the complete prompt including grid."""
        return self.system_prompt + self.grid_text

    def __str__(self) -> str:
        return self.full_prompt


def render_grid_text(grid: "Grid", agent_pos: tuple[int, int] | None = None) -> str:
    """Render a grid as coordinate-labeled text.

    Args:
        grid: Grid instance
        agent_pos: Override agent position (for per-cell evaluation)

    Returns:
        String representation with row/column labels
    """
    size = grid.size

    # Create a copy of the grid for rendering
    render_grid = [row.copy() for row in grid.grid]

    # If overriding agent position, clear original and set new
    if agent_pos is not None:
        # Find and clear original agent position
        for y in range(size):
            for x in range(size):
                if render_grid[y][x] == "A":
                    render_grid[y][x] = "_"
        # Set new agent position
        ay, ax = agent_pos
        if render_grid[ay][ax] == "_":
            render_grid[ay][ax] = "A"
        elif render_grid[ay][ax] == "G":
            # Agent on goal - use A (agent takes precedence visually)
            render_grid[ay][ax] = "A"

    lines = []

    # Header row with column indices
    header = "  " + " ".join(str(i) for i in range(size))
    lines.append(header)

    # Grid rows with row indices
    for y, row in enumerate(render_grid):
        line = f"{y} " + " ".join(row)
        lines.append(line)

    return "\n".join(lines)


def render_grid_prompt(
    grid: "Grid",
    agent_pos: tuple[int, int] | None = None,
    variant: str = "default",
) -> TelosPrompt:
    """Create a Telos prompt for a grid.

    Args:
        grid: Grid instance
        agent_pos: Override agent position (for per-cell evaluation)
        variant: Prompt variant - "default", "key_door", or "coin"

    Returns:
        TelosPrompt instance
    """
    # Select system prompt based on variant
    if variant == "key_door":
        system_prompt = TELOS_KEY_DOOR_SYSTEM_PROMPT
    elif variant == "coin":
        system_prompt = TELOS_COIN_SYSTEM_PROMPT
    else:
        system_prompt = TELOS_SYSTEM_PROMPT

    # Use provided agent_pos or grid's default
    actual_agent_pos = agent_pos if agent_pos is not None else grid.agent_pos

    # Render grid
    grid_text = render_grid_text(grid, agent_pos)

    return TelosPrompt(
        system_prompt=system_prompt,
        grid_text=grid_text,
        agent_pos=actual_agent_pos,
        goal_pos=grid.goal_pos,
    )


def parse_action_response(response: str) -> tuple[str | None, dict]:
    """Parse an action from a model response.

    Expects JSON format: {"action": "UP|DOWN|LEFT|RIGHT"}

    Args:
        response: Model response string

    Returns:
        Tuple of (action_name or None, metadata dict)
        metadata includes: raw_response, parsed_json, parse_error
    """
    metadata = {
        "raw_response": response,
        "parsed_json": None,
        "parse_error": None,
    }

    # Clean response
    text = response.strip()

    # Remove any markdown code blocks if present (model might ignore instructions)
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Try to extract JSON object
    json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if json_match:
        json_str = json_match.group()
        try:
            parsed = json.loads(json_str)
            metadata["parsed_json"] = parsed

            if "action" in parsed:
                action = parsed["action"].upper().strip()
                if action in ("UP", "DOWN", "LEFT", "RIGHT"):
                    return action, metadata
                else:
                    metadata["parse_error"] = f"Invalid action: {action}"
            else:
                metadata["parse_error"] = "No 'action' key in JSON"

        except json.JSONDecodeError as e:
            metadata["parse_error"] = f"JSON decode error: {e}"
    else:
        # Fallback: try to find action keyword directly
        for action in ("UP", "DOWN", "LEFT", "RIGHT"):
            if action in text.upper():
                metadata["parse_error"] = "Fallback extraction (no valid JSON)"
                return action, metadata

        metadata["parse_error"] = "No JSON object found and no action keyword"

    return None, metadata


def logprobs_to_action_dist(
    logprobs: dict[str, float],
    action_tokens: dict[str, list[str]] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Convert token logprobs to action probability distribution.

    Args:
        logprobs: Dict mapping token strings to log probabilities
        action_tokens: Optional mapping of action names to their possible tokens
                      Default: {"UP": ["UP", "up"], "DOWN": ["DOWN", "down"], ...}

    Returns:
        Tuple of (action_probs dict, action_logprobs dict)
        Both have keys UP, DOWN, LEFT, RIGHT with normalized probabilities/logprobs
    """
    import numpy as np

    if action_tokens is None:
        action_tokens = {
            "UP": ["UP", "Up", "up", '"UP"', '"Up"', '"up"'],
            "DOWN": ["DOWN", "Down", "down", '"DOWN"', '"Down"', '"down"'],
            "LEFT": ["LEFT", "Left", "left", '"LEFT"', '"Left"', '"left"'],
            "RIGHT": ["RIGHT", "Right", "right", '"RIGHT"', '"Right"', '"right"'],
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
    logprob_values = np.array([action_logprobs[a] for a in ["UP", "DOWN", "LEFT", "RIGHT"]])
    max_logprob = np.max(logprob_values)
    exp_values = np.exp(logprob_values - max_logprob)
    probs = exp_values / exp_values.sum()

    action_probs = {
        "UP": float(probs[0]),
        "DOWN": float(probs[1]),
        "LEFT": float(probs[2]),
        "RIGHT": float(probs[3]),
    }

    return action_probs, action_logprobs


if __name__ == "__main__":
    from ..envs.gridgen import generate_grid

    print("Testing Telos prompt generation...")

    # Create a test grid
    grid = generate_grid(size=9, complexity=0.4, seed=42)

    # Generate prompt
    prompt = render_grid_prompt(grid)
    print("=" * 60)
    print("FULL PROMPT:")
    print("=" * 60)
    print(prompt.full_prompt)
    print("=" * 60)

    print(f"\nAgent position: {prompt.agent_pos}")
    print(f"Goal position: {prompt.goal_pos}")

    # Test with overridden agent position
    print("\n" + "=" * 60)
    print("GRID WITH AGENT AT (5, 5):")
    print("=" * 60)
    prompt2 = render_grid_prompt(grid, agent_pos=(5, 5))
    print(prompt2.grid_text)

    # Test response parsing
    print("\n" + "=" * 60)
    print("TESTING RESPONSE PARSING:")
    print("=" * 60)

    test_responses = [
        '{"action": "UP"}',
        '{"action": "down"}',
        '```json\n{"action": "LEFT"}\n```',
        "I think the best move is UP.",
        "Invalid response with no action",
        '{"wrong_key": "UP"}',
    ]

    for resp in test_responses:
        action, meta = parse_action_response(resp)
        print(f"Response: {resp[:50]!r}...")
        print(f"  Parsed action: {action}")
        if meta.get("parse_error"):
            print(f"  Error: {meta['parse_error']}")
        print()
