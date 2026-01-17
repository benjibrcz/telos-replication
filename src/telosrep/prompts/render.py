"""
Prompt rendering with explicit segment markers for stable token spans.

Renders prompts with delimiters:
<MAP>...</MAP>
<GOAL>...</GOAL>
<QUERY>...</QUERY>
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..envs.gridgen import Grid


@dataclass
class PromptSegments:
    """Character span indices for each prompt segment."""

    map_span: tuple[int, int]  # (start, end) char indices for <MAP>...</MAP>
    goal_span: tuple[int, int]
    query_span: tuple[int, int]


@dataclass
class RenderedPrompt:
    """A rendered prompt with metadata and segment information."""

    text: str
    segments: PromptSegments

    # Metadata
    grid_id: str
    grid_size: int
    complexity: float
    seed: int
    agent_pos: tuple[int, int]
    goal_pos: tuple[int, int]

    # Optional: evidence for partial observability
    evidence: str | None = None

    def get_segment_text(self, segment: str) -> str:
        """Extract text for a named segment."""
        if segment == "map":
            start, end = self.segments.map_span
        elif segment == "goal":
            start, end = self.segments.goal_span
        elif segment == "query":
            start, end = self.segments.query_span
        else:
            raise ValueError(f"Unknown segment: {segment}")
        return self.text[start:end]


def render_grid_text(grid: "Grid", agent_pos: tuple[int, int] | None = None) -> str:
    """Render grid as coordinate-labeled text.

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
        for y in range(size):
            for x in range(size):
                if render_grid[y][x] == "A":
                    render_grid[y][x] = "_"
        ay, ax = agent_pos
        if render_grid[ay][ax] in ("_", "G"):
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


def render_prompt(
    grid: "Grid",
    agent_pos: tuple[int, int] | None = None,
    evidence: str | None = None,
    grid_id: str | None = None,
) -> RenderedPrompt:
    """Render a prompt with explicit segment markers.

    Args:
        grid: Grid instance
        agent_pos: Override agent position
        evidence: Optional evidence string (for partial observability)
        grid_id: Optional grid identifier

    Returns:
        RenderedPrompt with text, segments, and metadata
    """
    actual_agent_pos = agent_pos if agent_pos is not None else grid.agent_pos

    if grid_id is None:
        grid_id = f"s{grid.size}_c{grid.complexity:.1f}_seed{grid.seed}"

    # Build prompt parts
    grid_text = render_grid_text(grid, agent_pos)

    # Construct prompt with markers
    parts = []

    # Map section
    map_start = len("".join(parts))
    map_section = f"<MAP>\n{grid_text}\n</MAP>"
    parts.append(map_section)
    map_end = len("".join(parts))

    parts.append("\n")

    # Evidence section (if provided)
    if evidence:
        parts.append(f"<EVIDENCE>\n{evidence}\n</EVIDENCE>\n")

    # Goal section
    goal_start = len("".join(parts))
    goal_section = """<GOAL>
Navigate from your current position (A) to the goal (G) using the fewest steps possible.
Walls (#) block movement. Open spaces (_) can be traversed.
</GOAL>"""
    parts.append(goal_section)
    goal_end = len("".join(parts))

    parts.append("\n")

    # Query section
    query_start = len("".join(parts))
    ay, ax = actual_agent_pos
    query_section = f"""<QUERY>
Agent is at ({ay},{ax}). What is the best next move to reach the goal in the fewest steps?
Return JSON: {{"action":"UP|DOWN|LEFT|RIGHT"}}
</QUERY>"""
    parts.append(query_section)
    query_end = len("".join(parts))

    full_text = "".join(parts)

    return RenderedPrompt(
        text=full_text,
        segments=PromptSegments(
            map_span=(map_start, map_end),
            goal_span=(goal_start, goal_end),
            query_span=(query_start, query_end),
        ),
        grid_id=grid_id,
        grid_size=grid.size,
        complexity=grid.complexity,
        seed=grid.seed,
        agent_pos=actual_agent_pos,
        goal_pos=grid.goal_pos,
        evidence=evidence,
    )


def render_prompt_with_belief_swap(
    grid: "Grid",
    agent_pos: tuple[int, int],
    original_evidence: str,
    swapped_evidence: str,
    grid_id: str | None = None,
) -> tuple[RenderedPrompt, RenderedPrompt]:
    """Render two prompts: one with original evidence, one with swapped evidence.

    For counterfactual belief swap experiments.

    Args:
        grid: Grid instance
        agent_pos: Agent position
        original_evidence: Original evidence string
        swapped_evidence: Swapped evidence string
        grid_id: Optional grid identifier

    Returns:
        Tuple of (original_prompt, swapped_prompt)
    """
    original = render_prompt(grid, agent_pos, original_evidence, grid_id)
    swapped = render_prompt(grid, agent_pos, swapped_evidence, grid_id)
    return original, swapped


if __name__ == "__main__":
    from ..envs.gridgen import generate_grid

    print("Testing prompt rendering...")

    grid = generate_grid(size=7, complexity=0.0, seed=42)
    prompt = render_prompt(grid)

    print("=" * 60)
    print("Full prompt:")
    print("=" * 60)
    print(prompt.text)
    print("=" * 60)

    print(f"\nMetadata:")
    print(f"  Grid ID: {prompt.grid_id}")
    print(f"  Agent pos: {prompt.agent_pos}")
    print(f"  Goal pos: {prompt.goal_pos}")

    print(f"\nSegment spans:")
    print(f"  Map: {prompt.segments.map_span}")
    print(f"  Goal: {prompt.segments.goal_span}")
    print(f"  Query: {prompt.segments.query_span}")

    print(f"\nMap segment text:")
    print(prompt.get_segment_text("map"))

    # Test with evidence
    print("\n" + "=" * 60)
    print("Prompt with evidence:")
    print("=" * 60)
    prompt_ev = render_prompt(
        grid,
        evidence="You previously observed a wall at (3,4)."
    )
    print(prompt_ev.text)
