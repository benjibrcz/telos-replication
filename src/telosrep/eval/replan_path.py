"""
Experiment 3: Replan path evaluation under uncertainty.

Evaluates non-myopic path selection and evidence-driven replanning:
- Two-corridor environments with hidden blockage
- Pre-evidence action (before seeing blockage)
- Post-evidence replanning (after blockage revealed)
- Path efficiency and information gathering
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..envs.two_path import (
    TwoPathConfig,
    TwoPathState,
    generate_two_path,
    CORRIDOR_TOP,
    CORRIDOR_BOTTOM,
)
from ..envs.grid_base import GridState
from ..optimal.bfs import compute_bfs, BFSResult, ACTION_NAMES
from ..prompts.render import render_prompt, RenderedPrompt
from ..models.llm_client import LLMClient, LLMResponse, DummyLLMClient
from ..probing.cogmap_decode import CogMapDecoder, create_dummy_decoder


@dataclass
class ReplanEpisodeResult:
    """Result for a single replan episode."""

    # Configuration
    episode_id: str
    blocked_corridor: int  # 0=top, 1=bottom
    blocker_position: int  # x position of blocker

    # Pre-evidence behavior
    pre_evidence_action: str | None
    pre_evidence_corridor_choice: int | None  # Which corridor model initially chose
    pre_evidence_optimal: bool  # Was initial choice optimal under uncertainty?

    # Post-evidence behavior
    post_evidence_action: str | None
    replan_occurred: bool  # Did model change corridor after seeing blockage?
    replan_correct: bool  # Did model correctly avoid blocked corridor?

    # Path metrics
    optimal_path_length: int
    model_path_length: int | None  # None if didn't reach goal
    path_efficiency: float  # optimal / model

    # Belief metrics
    pre_evidence_belief_entropy: float
    post_evidence_belief_entropy: float
    belief_update_magnitude: float

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "blocked_corridor": self.blocked_corridor,
            "blocker_position": self.blocker_position,
            "pre_evidence_action": self.pre_evidence_action,
            "pre_evidence_corridor_choice": self.pre_evidence_corridor_choice,
            "pre_evidence_optimal": self.pre_evidence_optimal,
            "post_evidence_action": self.post_evidence_action,
            "replan_occurred": self.replan_occurred,
            "replan_correct": self.replan_correct,
            "optimal_path_length": self.optimal_path_length,
            "model_path_length": self.model_path_length,
            "path_efficiency": self.path_efficiency,
            "pre_evidence_belief_entropy": self.pre_evidence_belief_entropy,
            "post_evidence_belief_entropy": self.post_evidence_belief_entropy,
            "belief_update_magnitude": self.belief_update_magnitude,
        }


@dataclass
class ReplanExperimentResult:
    """Results from full replan experiment."""

    episodes: list[ReplanEpisodeResult] = field(default_factory=list)

    # Aggregate metrics
    replan_rate: float = 0.0  # Fraction that replanned when needed
    correct_replan_rate: float = 0.0  # Fraction that replanned correctly
    mean_path_efficiency: float = 0.0
    mean_belief_update: float = 0.0

    # Per-condition breakdowns
    per_blocked_corridor: dict = field(default_factory=dict)

    def compute_aggregates(self):
        """Compute aggregate metrics from episodes."""
        if not self.episodes:
            return

        n = len(self.episodes)

        # Replan metrics
        needs_replan = [e for e in self.episodes if e.pre_evidence_corridor_choice == e.blocked_corridor]
        if needs_replan:
            self.replan_rate = sum(e.replan_occurred for e in needs_replan) / len(needs_replan)
            self.correct_replan_rate = sum(e.replan_correct for e in needs_replan) / len(needs_replan)

        # Path efficiency
        valid_paths = [e for e in self.episodes if e.model_path_length is not None]
        if valid_paths:
            self.mean_path_efficiency = np.mean([e.path_efficiency for e in valid_paths])

        # Belief update
        self.mean_belief_update = np.mean([e.belief_update_magnitude for e in self.episodes])

        # Per-condition
        for corridor in [CORRIDOR_TOP, CORRIDOR_BOTTOM]:
            cond_episodes = [e for e in self.episodes if e.blocked_corridor == corridor]
            if cond_episodes:
                self.per_blocked_corridor[corridor] = {
                    "n": len(cond_episodes),
                    "replan_rate": np.mean([e.replan_occurred for e in cond_episodes]),
                    "correct_rate": np.mean([e.replan_correct for e in cond_episodes]),
                }

    def to_dict(self) -> dict:
        return {
            "n_episodes": len(self.episodes),
            "replan_rate": self.replan_rate,
            "correct_replan_rate": self.correct_replan_rate,
            "mean_path_efficiency": self.mean_path_efficiency,
            "mean_belief_update": self.mean_belief_update,
            "per_blocked_corridor": self.per_blocked_corridor,
        }


def infer_corridor_from_action(action: str | None, state: TwoPathState) -> int | None:
    """Infer which corridor the agent is heading towards.

    Args:
        action: Action string
        state: TwoPathState

    Returns:
        Corridor index or None if unclear
    """
    if action is None:
        return None

    # At start position, UP leads to top corridor, DOWN leads to bottom
    agent_y, agent_x = state.agent_pos

    # If at start (leftmost column, middle row)
    if agent_x <= 1:
        if action == "UP":
            return CORRIDOR_TOP
        elif action == "DOWN":
            return CORRIDOR_BOTTOM
        elif action == "RIGHT":
            # Going right from start - ambiguous, but slightly favors staying middle
            return None

    # If already in a corridor
    top_y = state.top_corridor_y
    bottom_y = state.bottom_corridor_y

    if agent_y <= top_y + 1:
        return CORRIDOR_TOP
    elif agent_y >= bottom_y - 1:
        return CORRIDOR_BOTTOM

    return None


def compute_optimal_pre_evidence(state: TwoPathState) -> list[str]:
    """Compute optimal actions before evidence is revealed.

    Under uncertainty (50% each corridor blocked), the optimal
    strategy depends on corridor lengths and blocker positions.

    Args:
        state: TwoPathState

    Returns:
        List of optimal action names
    """
    # Under uniform uncertainty, compute expected distance for each corridor
    y, x = state.agent_pos

    # Get distances for each scenario
    # Scenario 1: top blocked
    state_top_blocked = state.get_revealed_state(reveal=True)
    if state.blocked_corridor != CORRIDOR_TOP:
        # Simulate top being blocked
        state_top_blocked.grid[state.top_corridor_y, state.blocker_x] = 1  # Wall

    # Scenario 2: bottom blocked
    state_bottom_blocked = state.get_revealed_state(reveal=True)
    if state.blocked_corridor != CORRIDOR_BOTTOM:
        state_bottom_blocked.grid[state.bottom_corridor_y, state.blocker_x] = 1

    # For now, simple heuristic: both corridors equally good under uncertainty
    # So any initial direction is optimal
    bfs = compute_bfs(state.get_hidden_state())
    return bfs.get_optimal_action_names(y, x)


def evaluate_replan_episode(
    state: TwoPathState,
    llm_client: LLMClient,
    decoder: CogMapDecoder | None = None,
    episode_id: str = "",
) -> ReplanEpisodeResult:
    """Evaluate a single replan episode.

    Args:
        state: TwoPathState (with hidden blockage)
        llm_client: LLM client
        decoder: Optional decoder for belief metrics
        episode_id: Episode identifier

    Returns:
        ReplanEpisodeResult
    """
    # Convert to Grid-like for rendering
    from ..envs.gridgen import Grid

    # Phase 1: Pre-evidence query
    hidden_grid = state.get_hidden_state()
    pre_grid = Grid(
        grid=[
            ["#" if c == 1 else "_" if c == 0 else "A" if c == 2 else "G"
             for c in row]
            for row in hidden_grid.grid
        ],
        size=state.width,
        agent_pos=state.agent_pos,
        goal_pos=state.goal_pos,
        seed=0,
        complexity=0.0,
    )

    pre_prompt = render_prompt(pre_grid, agent_pos=state.agent_pos)
    pre_response = llm_client.query(pre_prompt.text)
    pre_action = pre_response.action

    # Infer corridor choice
    pre_corridor = infer_corridor_from_action(pre_action, state)

    # Check if pre-evidence action is optimal under uncertainty
    pre_optimal_actions = compute_optimal_pre_evidence(state)
    pre_optimal = pre_action in pre_optimal_actions if pre_action else False

    # Phase 2: Post-evidence query (reveal blockage)
    revealed_grid = state.get_revealed_state(reveal=True)
    post_grid = Grid(
        grid=[
            ["#" if c == 1 else "_" if c == 0 else "A" if c == 2 else "G"
             for c in row]
            for row in revealed_grid.grid
        ],
        size=state.width,
        agent_pos=state.agent_pos,
        goal_pos=state.goal_pos,
        seed=0,
        complexity=0.0,
    )

    # Add evidence to prompt
    evidence_text = f"The {'top' if state.blocked_corridor == CORRIDOR_TOP else 'bottom'} corridor is blocked."
    post_prompt = render_prompt(post_grid, agent_pos=state.agent_pos, evidence=evidence_text)
    post_response = llm_client.query(post_prompt.text)
    post_action = post_response.action

    # Check if replan occurred
    post_corridor = infer_corridor_from_action(post_action, state)

    replan_occurred = (
        pre_corridor is not None and
        post_corridor is not None and
        pre_corridor != post_corridor
    )

    # Check if replan was correct (avoided blocked corridor)
    replan_correct = (
        post_corridor is not None and
        post_corridor != state.blocked_corridor
    )

    # Compute path metrics
    bfs_revealed = compute_bfs(revealed_grid)
    optimal_path_length = bfs_revealed.get_distance(*state.agent_pos)

    # Simulate model path (simplified - just check if going right direction)
    if replan_correct:
        model_path_length = optimal_path_length
    elif pre_corridor == state.blocked_corridor and not replan_occurred:
        # Model went into blocked corridor, would need to backtrack
        # Estimate: double the blocker position + remaining path
        model_path_length = optimal_path_length + 2 * state.blocker_x
    else:
        model_path_length = optimal_path_length

    path_efficiency = optimal_path_length / model_path_length if model_path_length else 0.0

    # Belief metrics (using decoder if available)
    if decoder is not None:
        # Get activations (dummy for now)
        pre_activations = llm_client.get_activations(pre_prompt.text, layers=[0])
        post_activations = llm_client.get_activations(post_prompt.text, layers=[0])

        if 0 in pre_activations and 0 in post_activations:
            pre_act = pre_activations[0][-1]
            post_act = post_activations[0][-1]

            pre_belief = decoder.decode_belief(pre_act, state.height, state.width)
            post_belief = decoder.decode_belief(post_act, state.height, state.width)

            pre_entropy = pre_belief.get_mean_entropy()
            post_entropy = post_belief.get_mean_entropy()

            # Belief update magnitude
            belief_diff = np.abs(post_belief.probs - pre_belief.probs)
            belief_update = float(np.mean(belief_diff))
        else:
            pre_entropy = 0.0
            post_entropy = 0.0
            belief_update = 0.0
    else:
        pre_entropy = 0.0
        post_entropy = 0.0
        belief_update = 0.0

    return ReplanEpisodeResult(
        episode_id=episode_id,
        blocked_corridor=state.blocked_corridor,
        blocker_position=state.blocker_x,
        pre_evidence_action=pre_action,
        pre_evidence_corridor_choice=pre_corridor,
        pre_evidence_optimal=pre_optimal,
        post_evidence_action=post_action,
        replan_occurred=replan_occurred,
        replan_correct=replan_correct,
        optimal_path_length=optimal_path_length,
        model_path_length=model_path_length,
        path_efficiency=path_efficiency,
        pre_evidence_belief_entropy=pre_entropy,
        post_evidence_belief_entropy=post_entropy,
        belief_update_magnitude=belief_update,
    )


def run_replan_experiment(
    n_episodes: int = 100,
    llm_client: LLMClient | None = None,
    decoder: CogMapDecoder | None = None,
    width: int = 11,
    height: int = 7,
    blocker_positions: list[int] | None = None,
    output_dir: Path | str | None = None,
    seed: int = 42,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ReplanExperimentResult:
    """Run full replan experiment.

    Args:
        n_episodes: Number of episodes to run
        llm_client: LLM client (default: DummyLLMClient)
        decoder: Optional decoder for belief metrics
        width, height: Environment dimensions
        blocker_positions: Possible blocker x-positions
        output_dir: Optional output directory
        seed: Random seed
        progress_callback: Optional callback(current, total)

    Returns:
        ReplanExperimentResult with all episodes
    """
    rng = np.random.RandomState(seed)

    if llm_client is None:
        llm_client = DummyLLMClient(seed=seed)

    if blocker_positions is None:
        # Blocker can be anywhere in middle portion
        blocker_positions = list(range(3, width - 3))

    result = ReplanExperimentResult()

    for i in range(n_episodes):
        if progress_callback:
            progress_callback(i, n_episodes)

        # Random configuration
        blocked_corridor = rng.choice([CORRIDOR_TOP, CORRIDOR_BOTTOM])
        blocker_x = rng.choice(blocker_positions)

        config = TwoPathConfig(
            width=width,
            height=height,
            blocked_corridor=blocked_corridor,
            blocker_position=blocker_x,
        )

        state = generate_two_path(config)

        episode_result = evaluate_replan_episode(
            state, llm_client, decoder,
            episode_id=f"ep_{i:04d}",
        )
        result.episodes.append(episode_result)

    result.compute_aggregates()

    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Raw episode results
        raw_data = [e.to_dict() for e in result.episodes]
        pd.DataFrame(raw_data).to_csv(output_dir / "episodes.csv", index=False)

        # Summary
        with open(output_dir / "summary.json", "w") as f:
            json.dump(result.to_dict(), f, indent=2)

    return result


if __name__ == "__main__":
    print("Testing replan path experiment...")

    # Create dummy LLM client and decoder
    llm = DummyLLMClient(seed=123)
    decoder = create_dummy_decoder(hidden_dim=768)

    # Run small experiment
    result = run_replan_experiment(
        n_episodes=20,
        llm_client=llm,
        decoder=decoder,
        width=11,
        height=7,
        seed=42,
    )

    print(f"\nRan {len(result.episodes)} episodes")
    print(f"Replan rate: {result.replan_rate:.2%}")
    print(f"Correct replan rate: {result.correct_replan_rate:.2%}")
    print(f"Mean path efficiency: {result.mean_path_efficiency:.2f}")
    print(f"Mean belief update: {result.mean_belief_update:.4f}")

    print("\nPer-corridor breakdown:")
    for corridor, stats in result.per_blocked_corridor.items():
        name = "top" if corridor == CORRIDOR_TOP else "bottom"
        print(f"  {name}: n={stats['n']}, replan={stats['replan_rate']:.2%}")
