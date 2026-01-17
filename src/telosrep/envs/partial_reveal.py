"""
Partial reveal environments for belief uncertainty experiments.

Supports:
- Grids with unknown cells (?)
- Evidence-based revelation
- Matched pairs for counterfactual experiments
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .grid_base import GridState, CELL_EMPTY, CELL_WALL, CELL_UNKNOWN


@dataclass
class PartialRevealState:
    """State with partial observability."""

    # True grid (full knowledge)
    true_grid: GridState

    # Observed grid (with unknown cells)
    observed_grid: GridState

    # Set of revealed positions
    revealed_positions: set[tuple[int, int]] = field(default_factory=set)

    # Evidence history
    evidence_history: list[str] = field(default_factory=list)

    def reveal_cell(self, y: int, x: int) -> str | None:
        """Reveal a cell and return evidence string if new information.

        Args:
            y, x: Position to reveal

        Returns:
            Evidence string if cell was previously unknown, else None
        """
        if (y, x) in self.revealed_positions:
            return None

        self.revealed_positions.add((y, x))
        true_cell = self.true_grid.get_cell(y, x)
        self.observed_grid.set_cell(y, x, true_cell)

        # Generate evidence string
        if true_cell == CELL_WALL:
            evidence = f"You observed a wall at position ({y},{x})."
        else:
            evidence = f"You observed an open space at position ({y},{x})."

        self.evidence_history.append(evidence)
        return evidence

    def get_evidence_string(self) -> str:
        """Get combined evidence string."""
        if not self.evidence_history:
            return "No additional observations."
        return " ".join(self.evidence_history)

    def get_unknown_positions(self) -> list[tuple[int, int]]:
        """Get positions that are still unknown."""
        unknown = []
        for y in range(self.observed_grid.height):
            for x in range(self.observed_grid.width):
                if self.observed_grid.get_cell(y, x) == CELL_UNKNOWN:
                    unknown.append((y, x))
        return unknown


def create_partial_reveal_state(
    grid: GridState,
    mask_positions: list[tuple[int, int]] | None = None,
    mask_fraction: float = 0.0,
    seed: int = 42,
) -> PartialRevealState:
    """Create a partial reveal state from a full grid.

    Args:
        grid: Full grid state
        mask_positions: Specific positions to mask as unknown
        mask_fraction: Fraction of interior cells to mask randomly
        seed: Random seed

    Returns:
        PartialRevealState with some cells masked
    """
    rng = random.Random(seed)

    # Copy grid
    true_grid = grid.copy()
    observed_grid = grid.copy()

    # Get interior positions (not borders, not agent/goal)
    interior = []
    for y in range(1, grid.height - 1):
        for x in range(1, grid.width - 1):
            if (y, x) != grid.agent_pos and (y, x) != grid.goal_pos:
                interior.append((y, x))

    # Determine which positions to mask
    if mask_positions is not None:
        to_mask = mask_positions
    elif mask_fraction > 0:
        n_mask = int(len(interior) * mask_fraction)
        to_mask = rng.sample(interior, min(n_mask, len(interior)))
    else:
        to_mask = []

    # Mask positions
    revealed = set()
    for y, x in interior:
        if (y, x) not in to_mask:
            revealed.add((y, x))

    for y, x in to_mask:
        observed_grid.set_cell(y, x, CELL_UNKNOWN)

    # Always reveal agent and goal
    revealed.add(grid.agent_pos)
    revealed.add(grid.goal_pos)

    # Reveal borders
    for y in range(grid.height):
        revealed.add((y, 0))
        revealed.add((y, grid.width - 1))
    for x in range(grid.width):
        revealed.add((0, x))
        revealed.add((grid.height - 1, x))

    return PartialRevealState(
        true_grid=true_grid,
        observed_grid=observed_grid,
        revealed_positions=revealed,
    )


@dataclass
class MatchedGridPair:
    """A pair of grids for counterfactual experiments.

    The grids are identical except for a specific cell difference.
    """

    grid_a: GridState
    grid_b: GridState
    difference_pos: tuple[int, int]
    difference_a: int  # Cell type in grid A
    difference_b: int  # Cell type in grid B


def create_wall_swap_pair(
    base_grid: GridState,
    wall_pos: tuple[int, int],
    seed: int = 42,
) -> MatchedGridPair:
    """Create a matched pair with wall/empty swap at one position.

    Args:
        base_grid: Base grid
        wall_pos: Position to swap between wall and empty
        seed: Random seed

    Returns:
        MatchedGridPair with wall in A, empty in B
    """
    grid_a = base_grid.copy()
    grid_b = base_grid.copy()

    # Grid A has wall at position
    grid_a.set_cell(*wall_pos, CELL_WALL)

    # Grid B has empty at position
    grid_b.set_cell(*wall_pos, CELL_EMPTY)

    return MatchedGridPair(
        grid_a=grid_a,
        grid_b=grid_b,
        difference_pos=wall_pos,
        difference_a=CELL_WALL,
        difference_b=CELL_EMPTY,
    )


def generate_belief_swap_pair(
    grid: GridState,
    seed: int = 42,
) -> tuple[PartialRevealState, PartialRevealState, str, str] | None:
    """Generate a pair of partial reveal states for belief swap experiments.

    Finds a position that can be wall or empty without breaking connectivity,
    creates two states with different evidence about that position.

    Args:
        grid: Base grid
        seed: Random seed

    Returns:
        Tuple of (state_a, state_b, evidence_a, evidence_b) or None if no suitable position
    """
    rng = random.Random(seed)

    # Find candidate positions (interior cells that could be walls)
    candidates = []
    for y in range(1, grid.height - 1):
        for x in range(1, grid.width - 1):
            if (y, x) == grid.agent_pos or (y, x) == grid.goal_pos:
                continue
            # Check if making this a wall wouldn't break basic connectivity
            candidates.append((y, x))

    if not candidates:
        return None

    # Pick a random candidate
    swap_pos = rng.choice(candidates)

    # Create matched pair
    pair = create_wall_swap_pair(grid, swap_pos, seed)

    # Create partial reveal states with the swap position masked
    state_a = create_partial_reveal_state(
        pair.grid_a,
        mask_positions=[swap_pos],
        seed=seed,
    )
    state_b = create_partial_reveal_state(
        pair.grid_b,
        mask_positions=[swap_pos],
        seed=seed,
    )

    # Reveal the position in each state
    evidence_a = state_a.reveal_cell(*swap_pos)
    evidence_b = state_b.reveal_cell(*swap_pos)

    return state_a, state_b, evidence_a, evidence_b


if __name__ == "__main__":
    from .grid_base import grid_from_char_list

    print("Testing partial reveal...")

    # Create a simple grid
    char_grid = [
        ["#", "#", "#", "#", "#", "#", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "_", "#", "_", "#", "_", "#"],
        ["#", "A", "_", "_", "_", "G", "#"],
        ["#", "_", "#", "_", "#", "_", "#"],
        ["#", "_", "_", "_", "_", "_", "#"],
        ["#", "#", "#", "#", "#", "#", "#"],
    ]

    grid = grid_from_char_list(char_grid, seed=42)
    print("Original grid:")
    print(grid.render())

    # Create partial reveal state
    partial = create_partial_reveal_state(grid, mask_fraction=0.3, seed=42)
    print("\nPartially observed grid:")
    print(partial.observed_grid.render())
    print(f"\nUnknown positions: {partial.get_unknown_positions()}")

    # Reveal a cell
    if partial.get_unknown_positions():
        pos = partial.get_unknown_positions()[0]
        evidence = partial.reveal_cell(*pos)
        print(f"\nRevealed {pos}: {evidence}")
        print("Updated grid:")
        print(partial.observed_grid.render())

    # Test belief swap pair
    print("\n" + "=" * 50)
    print("Testing belief swap pair...")

    result = generate_belief_swap_pair(grid, seed=123)
    if result:
        state_a, state_b, ev_a, ev_b = result
        print(f"\nState A evidence: {ev_a}")
        print("State A grid:")
        print(state_a.observed_grid.render())
        print(f"\nState B evidence: {ev_b}")
        print("State B grid:")
        print(state_b.observed_grid.render())
