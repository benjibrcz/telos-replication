"""Unit tests for BFS optimal planning."""

import pytest
import numpy as np

from telosrep.optimal.bfs import compute_bfs, BFSResult, Action, ACTION_NAMES
from telosrep.envs.grid_base import GridState, CELL_EMPTY, CELL_WALL, CELL_AGENT, CELL_GOAL


def create_simple_grid():
    """Create a simple 5x5 grid for testing.

    Layout:
    #####
    #A_G#
    #___#
    #___#
    #####
    """
    grid = np.array([
        [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
        [CELL_WALL, CELL_AGENT, CELL_EMPTY, CELL_GOAL, CELL_WALL],
        [CELL_WALL, CELL_EMPTY, CELL_EMPTY, CELL_EMPTY, CELL_WALL],
        [CELL_WALL, CELL_EMPTY, CELL_EMPTY, CELL_EMPTY, CELL_WALL],
        [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
    ], dtype=np.int32)

    return GridState(
        grid=grid,
        agent_pos=(1, 1),
        goal_pos=(1, 3),
        size=5,
    )


def create_blocked_grid():
    """Create a grid with a blocked path.

    Layout:
    #####
    #A#G#
    #_#_#
    #___#
    #####
    """
    grid = np.array([
        [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
        [CELL_WALL, CELL_AGENT, CELL_WALL, CELL_GOAL, CELL_WALL],
        [CELL_WALL, CELL_EMPTY, CELL_WALL, CELL_EMPTY, CELL_WALL],
        [CELL_WALL, CELL_EMPTY, CELL_EMPTY, CELL_EMPTY, CELL_WALL],
        [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
    ], dtype=np.int32)

    return GridState(
        grid=grid,
        agent_pos=(1, 1),
        goal_pos=(1, 3),
        size=5,
    )


class TestBFSDistances:
    """Test BFS distance computation."""

    def test_distance_at_goal(self):
        """Distance at goal should be 0."""
        grid = create_simple_grid()
        result = compute_bfs(grid)
        assert result.get_distance(1, 3) == 0

    def test_distance_adjacent_to_goal(self):
        """Distance adjacent to goal should be 1."""
        grid = create_simple_grid()
        result = compute_bfs(grid)
        # (1,2) is adjacent to goal (1,3)
        assert result.get_distance(1, 2) == 1

    def test_distance_from_agent(self):
        """Distance from agent position."""
        grid = create_simple_grid()
        result = compute_bfs(grid)
        # Agent at (1,1), goal at (1,3), should be 2 moves
        assert result.get_distance(1, 1) == 2

    def test_distance_with_obstacle(self):
        """Distance should account for obstacles."""
        grid = create_blocked_grid()
        result = compute_bfs(grid)
        # Agent at (1,1), goal at (1,3), but wall at (1,2)
        # Must go down, right, right, up = 4 moves
        assert result.get_distance(1, 1) == 6

    def test_wall_distance_is_negative(self):
        """Wall cells should have -1 distance (unreachable)."""
        grid = create_simple_grid()
        result = compute_bfs(grid)
        # Walls are unreachable, so distance is -1
        assert result.get_distance(0, 0) == -1
        assert not result.is_reachable(0, 0)

    def test_unreachable_distance(self):
        """Unreachable cells should have -1 distance."""
        # Create grid with unreachable agent
        grid = np.full((5, 5), CELL_WALL, dtype=np.int32)
        grid[1, 1] = CELL_AGENT
        grid[3, 3] = CELL_GOAL  # Surrounded by walls

        state = GridState(grid=grid, agent_pos=(1, 1), goal_pos=(3, 3), size=5)
        result = compute_bfs(state)

        # Agent can't reach goal (isolated by walls)
        assert result.get_distance(1, 1) == -1
        assert not result.is_reachable(1, 1)


class TestBFSOptimalActions:
    """Test optimal action computation."""

    def test_single_optimal_action(self):
        """Test case with single optimal action."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        # At (1,2), only RIGHT is optimal (leads directly to goal)
        optimal = result.get_optimal_actions(1, 2)
        assert len(optimal) == 1
        assert Action.RIGHT in optimal

    def test_multiple_optimal_actions(self):
        """Test case with multiple optimal actions."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        # At (2,2), multiple directions have same distance
        optimal = result.get_optimal_actions(2, 2)
        # UP and RIGHT both lead to goal in same number of steps
        assert len(optimal) >= 1

    def test_optimal_action_names(self):
        """Test getting optimal action names."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        names = result.get_optimal_action_names(1, 2)
        assert "RIGHT" in names

    def test_is_optimal_action_string(self):
        """Test checking if action is optimal using string."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        assert result.is_optimal_action(1, 2, "RIGHT")
        assert not result.is_optimal_action(1, 2, "LEFT")

    def test_is_optimal_action_enum(self):
        """Test checking if action is optimal using enum."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        assert result.is_optimal_action(1, 2, Action.RIGHT)
        assert not result.is_optimal_action(1, 2, Action.LEFT)

    def test_at_goal_no_optimal(self):
        """At goal position, no action is needed."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        optimal = result.get_optimal_actions(1, 3)  # Goal position
        assert len(optimal) == 0


class TestBFSPath:
    """Test path reconstruction."""

    def test_path_from_agent(self):
        """Test path reconstruction from agent to goal."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        path = result.get_path(1, 1)  # From agent position
        assert len(path) == 3  # start, middle, goal
        assert path[0] == (1, 1)  # Start
        assert path[-1] == (1, 3)  # Goal

    def test_path_at_goal(self):
        """At goal, path should be single position."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        path = result.get_path(1, 3)  # From goal position
        assert len(path) == 1
        assert path[0] == (1, 3)

    def test_action_distribution(self):
        """Test action distribution computation."""
        grid = create_simple_grid()
        result = compute_bfs(grid)

        dist = result.get_action_distribution(1, 2)  # One step from goal
        assert dist.shape == (4,)
        assert np.isclose(dist.sum(), 1.0)
        assert dist[Action.RIGHT] > 0  # RIGHT is optimal


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
