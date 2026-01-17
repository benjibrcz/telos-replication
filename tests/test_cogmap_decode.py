"""Unit tests for cognitive map decoder."""

import pytest
import numpy as np

from telosrep.probing.cogmap_decode import (
    CogMapDecoder,
    BeliefGrid,
    create_dummy_decoder,
    CELL_EMPTY,
    CELL_WALL,
    CELL_AGENT,
    CELL_GOAL,
    N_CLASSES,
)


class TestBeliefGrid:
    """Test BeliefGrid dataclass."""

    def test_init(self):
        """Test initialization."""
        probs = np.random.dirichlet(np.ones(N_CLASSES), size=(5, 5))
        belief = BeliefGrid(probs=probs, height=5, width=5)

        assert belief.height == 5
        assert belief.width == 5
        assert belief.probs.shape == (5, 5, N_CLASSES)

    def test_wall_probs(self):
        """Test wall probability extraction."""
        probs = np.zeros((5, 5, N_CLASSES))
        probs[:, :, CELL_WALL] = 0.5

        belief = BeliefGrid(probs=probs, height=5, width=5)

        assert belief.wall_probs.shape == (5, 5)
        assert np.allclose(belief.wall_probs, 0.5)

    def test_empty_probs(self):
        """Test empty probability extraction."""
        probs = np.zeros((5, 5, N_CLASSES))
        probs[:, :, CELL_EMPTY] = 0.3

        belief = BeliefGrid(probs=probs, height=5, width=5)

        assert np.allclose(belief.empty_probs, 0.3)

    def test_agent_probs(self):
        """Test agent probability extraction."""
        probs = np.zeros((5, 5, N_CLASSES))
        probs[:, :, CELL_AGENT] = 0.1

        belief = BeliefGrid(probs=probs, height=5, width=5)

        assert np.allclose(belief.agent_probs, 0.1)

    def test_goal_probs(self):
        """Test goal probability extraction."""
        probs = np.zeros((5, 5, N_CLASSES))
        probs[:, :, CELL_GOAL] = 0.1

        belief = BeliefGrid(probs=probs, height=5, width=5)

        assert np.allclose(belief.goal_probs, 0.1)

    def test_get_argmax_cell(self):
        """Test argmax cell type."""
        probs = np.zeros((5, 5, N_CLASSES))
        probs[2, 3, CELL_WALL] = 0.9  # Wall is most likely at (2,3)

        belief = BeliefGrid(probs=probs, height=5, width=5)

        assert belief.get_argmax_cell(2, 3) == CELL_WALL

    def test_get_entropy(self):
        """Test entropy computation."""
        # Uniform distribution has maximum entropy
        probs = np.ones((5, 5, N_CLASSES)) / N_CLASSES
        belief = BeliefGrid(probs=probs, height=5, width=5)

        entropy = belief.get_entropy()
        assert entropy.shape == (5, 5)
        # Entropy of uniform over 4 classes = log2(4) = 2
        assert np.allclose(entropy, 2.0, atol=0.1)

    def test_get_entropy_deterministic(self):
        """Test entropy for deterministic distribution."""
        probs = np.zeros((5, 5, N_CLASSES))
        probs[:, :, 0] = 1.0  # All mass on class 0

        belief = BeliefGrid(probs=probs, height=5, width=5)

        entropy = belief.get_entropy()
        # Deterministic has zero entropy
        assert np.allclose(entropy, 0.0, atol=0.1)

    def test_get_mean_entropy(self):
        """Test mean entropy computation."""
        probs = np.ones((5, 5, N_CLASSES)) / N_CLASSES
        belief = BeliefGrid(probs=probs, height=5, width=5)

        mean_entropy = belief.get_mean_entropy()
        assert isinstance(mean_entropy, float)


class TestCogMapDecoder:
    """Test CogMapDecoder class."""

    def test_create_dummy_decoder(self):
        """Test dummy decoder creation."""
        decoder = create_dummy_decoder(hidden_dim=64, grid_size=10)

        assert decoder.hidden_dim == 64
        assert decoder.grid_size == 10
        assert decoder.device == "cpu"

    def test_decode_belief_shape(self):
        """Test belief decoding output shape."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        belief = decoder.decode_belief(activation, height=7, width=7)

        assert belief.probs.shape == (7, 7, N_CLASSES)
        assert belief.height == 7
        assert belief.width == 7

    def test_decode_belief_valid_probs(self):
        """Test that decoded beliefs are valid probabilities."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        belief = decoder.decode_belief(activation, height=7, width=7)

        # All probs should be non-negative
        assert np.all(belief.probs >= 0)

        # Should sum to 1 along class dimension
        sums = belief.probs.sum(axis=-1)
        assert np.allclose(sums, 1.0, atol=1e-5)

    def test_decode_argmax_shape(self):
        """Test argmax decoding output."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        grid = decoder.decode_argmax(activation, height=7, width=7)

        assert grid.grid.shape == (7, 7)
        assert grid.size == 7

    def test_decode_argmax_has_agent(self):
        """Test that argmax grid has agent position set."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        grid = decoder.decode_argmax(
            activation, height=7, width=7,
            constrain_single_agent=True,
        )

        # The agent_pos should be set
        assert grid.agent_pos is not None
        assert len(grid.agent_pos) == 2
        y, x = grid.agent_pos
        assert 0 <= y < 7 and 0 <= x < 7

    def test_decode_argmax_has_goal(self):
        """Test that argmax grid has exactly one goal."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        grid = decoder.decode_argmax(
            activation, height=7, width=7,
            constrain_single_goal=True,
        )

        goal_count = np.sum(grid.grid == CELL_GOAL)
        assert goal_count == 1

    def test_decode_samples_count(self):
        """Test that correct number of samples are generated."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        samples = decoder.decode_samples(
            activation, height=7, width=7, n_samples=15
        )

        assert len(samples) == 15

    def test_decode_samples_shape(self):
        """Test that samples have correct shape."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        samples = decoder.decode_samples(
            activation, height=7, width=7, n_samples=5
        )

        for sample in samples:
            assert sample.grid.shape == (7, 7)
            assert sample.size == 7

    def test_decode_samples_valid(self):
        """Test that samples are valid grids."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        samples = decoder.decode_samples(
            activation, height=7, width=7, n_samples=10
        )

        for sample in samples:
            # Each sample should have exactly one agent
            assert np.sum(sample.grid == CELL_AGENT) == 1
            # Each sample should have exactly one goal
            assert np.sum(sample.grid == CELL_GOAL) == 1
            # Agent and goal should be at recorded positions
            assert sample.grid[sample.agent_pos] == CELL_AGENT
            assert sample.grid[sample.goal_pos] == CELL_GOAL

    def test_decode_samples_reproducible(self):
        """Test that samples are reproducible with same seed."""
        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)

        samples1 = decoder.decode_samples(
            activation, height=7, width=7, n_samples=5, seed=42
        )
        samples2 = decoder.decode_samples(
            activation, height=7, width=7, n_samples=5, seed=42
        )

        for s1, s2 in zip(samples1, samples2):
            assert np.array_equal(s1.grid, s2.grid)


class TestDecoderIntegration:
    """Integration tests for decoder with BFS."""

    def test_decoded_grid_can_run_bfs(self):
        """Test that decoded grids can be used with BFS."""
        from telosrep.optimal.bfs import compute_bfs

        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        grid = decoder.decode_argmax(activation, height=7, width=7)

        # Should not raise
        result = compute_bfs(grid)

        assert result.distances.shape == (7, 7)

    def test_decoded_samples_can_run_bayes_risk(self):
        """Test that decoded samples can be used with Bayes-risk."""
        from telosrep.optimal.belief_risk import compute_bayes_risk_action

        decoder = create_dummy_decoder(hidden_dim=64)

        activation = np.random.randn(64).astype(np.float32)
        true_grid = decoder.decode_argmax(activation, height=7, width=7)
        samples = decoder.decode_samples(activation, height=7, width=7, n_samples=10)

        # Set consistent agent positions
        y, x = true_grid.agent_pos
        for s in samples:
            s.agent_pos = (y, x)

        # Should not raise
        result = compute_bayes_risk_action(true_grid, samples, y, x)

        assert result.expected_distances.shape == (4,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
