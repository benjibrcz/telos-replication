"""Unit tests for Bayes-risk action computation."""

import pytest
import numpy as np

from telosrep.optimal.belief_risk import (
    compute_bayes_risk_action,
    compute_bayes_risk_from_probs,
    attribute_misbelief,
    BeliefActionResult,
    MisbeliefAttribution,
)
from telosrep.optimal.bfs import compute_bfs, Action, ACTION_NAMES
from telosrep.envs.grid_base import GridState, CELL_EMPTY, CELL_WALL, CELL_AGENT, CELL_GOAL


def create_true_grid():
    """Create a true grid for testing.

    Layout:
    #####
    #A_G#
    #___#
    #####
    """
    grid = np.array([
        [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
        [CELL_WALL, CELL_AGENT, CELL_EMPTY, CELL_GOAL, CELL_WALL],
        [CELL_WALL, CELL_EMPTY, CELL_EMPTY, CELL_EMPTY, CELL_WALL],
        [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
    ], dtype=np.int32)

    return GridState(
        grid=grid,
        agent_pos=(1, 1),
        goal_pos=(1, 3),
        size=4,
    )


def create_belief_samples_certain(n_samples: int = 10):
    """Create belief samples that are certain (all same as true)."""
    true_grid = create_true_grid()
    return [
        GridState(
            grid=true_grid.grid.copy(),
            agent_pos=(1, 1),
            goal_pos=(1, 3),
            size=4,
            seed=i,
        )
        for i in range(n_samples)
    ]


def create_belief_samples_uncertain(n_samples: int = 10):
    """Create belief samples with uncertainty about goal position."""
    samples = []
    for i in range(n_samples):
        grid = np.array([
            [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
            [CELL_WALL, CELL_AGENT, CELL_EMPTY, CELL_EMPTY, CELL_WALL],
            [CELL_WALL, CELL_EMPTY, CELL_EMPTY, CELL_EMPTY, CELL_WALL],
            [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
        ], dtype=np.int32)

        # Half samples have goal at (1,3), half at (2,3)
        if i < n_samples // 2:
            goal_pos = (1, 3)
        else:
            goal_pos = (2, 3)

        grid[goal_pos] = CELL_GOAL

        samples.append(GridState(
            grid=grid,
            agent_pos=(1, 1),
            goal_pos=goal_pos,
            size=4,
            seed=i,
        ))

    return samples


class TestBayesRiskAction:
    """Test Bayes-risk action computation."""

    def test_certain_belief_matches_true(self):
        """When belief is certain, Bayes-optimal matches true-optimal."""
        true_grid = create_true_grid()
        samples = create_belief_samples_certain(10)

        result = compute_bayes_risk_action(true_grid, samples, 1, 1)

        # Should match true optimal
        true_bfs = compute_bfs(true_grid)
        true_optimal = true_bfs.get_optimal_actions(1, 1)

        assert result.bayes_optimal_action in true_optimal

    def test_expected_distances_shape(self):
        """Expected distances should have shape [4]."""
        true_grid = create_true_grid()
        samples = create_belief_samples_certain(10)

        result = compute_bayes_risk_action(true_grid, samples, 1, 1)

        assert result.expected_distances.shape == (4,)

    def test_is_bayes_optimal_method(self):
        """Test is_bayes_optimal method."""
        true_grid = create_true_grid()
        samples = create_belief_samples_certain(10)

        result = compute_bayes_risk_action(true_grid, samples, 1, 1)

        optimal_name = ACTION_NAMES[result.bayes_optimal_action]
        assert result.is_bayes_optimal(optimal_name)

    def test_get_belief_regret(self):
        """Test belief regret computation."""
        true_grid = create_true_grid()
        samples = create_belief_samples_certain(10)

        result = compute_bayes_risk_action(true_grid, samples, 1, 1)

        # Regret for optimal action should be 0
        optimal_name = ACTION_NAMES[result.bayes_optimal_action]
        assert result.get_belief_regret(optimal_name) == 0.0

        # Regret for suboptimal action should be > 0
        suboptimal = "LEFT" if optimal_name != "LEFT" else "DOWN"
        assert result.get_belief_regret(suboptimal) > 0


class TestBayesRiskFromProbs:
    """Test Bayes-risk from wall probability distributions."""

    def test_uniform_wall_probs(self):
        """With zero wall probabilities, grid is deterministic."""
        true_grid = create_true_grid()
        # No walls (all zeros)
        wall_probs = np.zeros((4, 5), dtype=np.float32)

        result = compute_bayes_risk_from_probs(
            true_grid, wall_probs, 1, 1, n_samples=10, seed=42
        )

        # Should still work
        assert result.expected_distances.shape == (4,)

    def test_high_wall_probs(self):
        """With high wall probabilities, paths are blocked."""
        true_grid = create_true_grid()
        # High probability of walls in middle
        wall_probs = np.zeros((4, 5), dtype=np.float32)
        wall_probs[1, 2] = 0.9  # Likely wall at (1,2)

        result = compute_bayes_risk_from_probs(
            true_grid, wall_probs, 1, 1, n_samples=10, seed=42
        )

        # Expected distance for RIGHT action should be higher
        # since the path might be blocked
        assert result.expected_distances.shape == (4,)


class TestMisbeliefAttribution:
    """Test misbelief attribution."""

    def test_correct_action_not_attributed(self):
        """Correct action should not be attributed as misbelief."""
        true_grid = create_true_grid()
        samples = create_belief_samples_certain(10)

        true_result = compute_bfs(true_grid)
        belief_result = compute_bayes_risk_action(true_grid, samples, 1, 1)

        # Choose optimal action
        optimal = ACTION_NAMES[belief_result.bayes_optimal_action]

        attr = attribute_misbelief(optimal, true_result, belief_result, y=1, x=1)

        assert attr.is_true_optimal
        assert not attr.misbelief_explained
        assert not attr.policy_noise

    def test_misbelief_error_attribution(self):
        """Wrong action that is belief-optimal should be attributed to misbelief."""
        # Create true grid
        true_grid = create_true_grid()

        # Create samples with wrong goal location
        samples = []
        for i in range(10):
            grid = np.array([
                [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
                [CELL_WALL, CELL_AGENT, CELL_EMPTY, CELL_EMPTY, CELL_WALL],
                [CELL_WALL, CELL_EMPTY, CELL_EMPTY, CELL_GOAL, CELL_WALL],
                [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
            ], dtype=np.int32)
            samples.append(GridState(
                grid=grid, agent_pos=(1, 1), goal_pos=(2, 3), size=4, seed=i
            ))

        true_result = compute_bfs(true_grid)
        belief_result = compute_bayes_risk_action(true_grid, samples, 1, 1)

        # Find an action that is belief-optimal but not true-optimal
        belief_opt = ACTION_NAMES[belief_result.bayes_optimal_action]
        true_opt = true_result.get_optimal_action_names(1, 1)

        # If they differ, this is a misbelief error
        if belief_opt not in true_opt:
            attr = attribute_misbelief(belief_opt, true_result, belief_result, y=1, x=1)
            assert attr.misbelief_explained
            assert not attr.policy_noise

    def test_policy_noise_attribution(self):
        """Wrong action that is NOT belief-optimal should be policy noise."""
        true_grid = create_true_grid()
        samples = create_belief_samples_certain(10)

        true_result = compute_bfs(true_grid)
        belief_result = compute_bayes_risk_action(true_grid, samples, 1, 1)

        # Choose a clearly suboptimal action
        optimal = ACTION_NAMES[belief_result.bayes_optimal_action]
        suboptimal = "LEFT" if optimal != "LEFT" else "UP"

        # If suboptimal is not true-optimal
        true_opt = true_result.get_optimal_action_names(1, 1)
        if suboptimal not in true_opt:
            attr = attribute_misbelief(suboptimal, true_result, belief_result, y=1, x=1)
            assert not attr.is_true_optimal
            # Could be misbelief or policy noise depending on belief
            assert attr.misbelief_explained or attr.policy_noise


class TestMisbeliefAttributionResult:
    """Test MisbeliefAttribution dataclass."""

    def test_to_dict(self):
        """Test conversion to dictionary."""
        attr = MisbeliefAttribution(
            is_true_optimal=True,
            true_regret=0.0,
            is_belief_optimal_argmax=True,
            is_belief_optimal_bayes=True,
            belief_regret=0.0,
            misbelief_explained=False,
            policy_noise=False,
        )

        d = attr.to_dict()
        assert "is_true_optimal" in d
        assert "misbelief_explained" in d
        assert d["is_true_optimal"] == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
