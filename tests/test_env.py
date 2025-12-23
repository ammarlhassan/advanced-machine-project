"""
Unit Tests for GridWorld Environment
AIE322 Advanced ML Final Project
"""

import pytest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.gridworld import GridWorldEnv, create_default_gridworld, Action, CellType


class TestGridWorldEnv:
    """Test suite for GridWorld environment."""

    def setup_method(self):
        """Set up test environment."""
        self.env = create_default_gridworld('small', seed=42)

    def test_reset(self):
        """Test environment reset."""
        state, info = self.env.reset()

        assert state == 0, "Initial state should be 0 (top-left)"
        assert 'pos' in info
        assert info['pos'] == (0, 0)
        assert self.env.done == False
        assert self.env.steps == 0

    def test_state_space(self):
        """Test state space dimensions."""
        n_states = self.env.get_state_space()
        assert n_states == 25, "5x5 grid should have 25 states"

    def test_action_space(self):
        """Test action space."""
        n_actions = self.env.get_action_space()
        assert n_actions == 4, "Should have 4 actions (UP, DOWN, LEFT, RIGHT)"

    def test_step_valid(self):
        """Test valid step transitions."""
        self.env.reset()

        # Move down
        next_state, reward, terminated, truncated, info = self.env.step(Action.DOWN)
        assert next_state == 5, "Moving down from (0,0) should go to state 5"
        assert reward == self.env.step_reward
        assert terminated == False

        # Move right
        next_state, reward, terminated, truncated, info = self.env.step(Action.RIGHT)
        assert next_state == 6, "Moving right from (1,0) should go to state 6"

    def test_step_wall_collision(self):
        """Test wall collision (agent stays in place)."""
        self.env.reset()

        # Try to move into wall at (1,1)
        self.env.agent_pos = (0, 1)
        initial_state = self.env.get_state()

        next_state, reward, _, _, _ = self.env.step(Action.DOWN)
        # Should stay in place if (1,1) is a wall
        if (1, 1) in self.env.walls:
            assert next_state == initial_state

    def test_step_boundary(self):
        """Test boundary collision (agent stays in place)."""
        self.env.reset()

        # Try to move up from (0,0)
        next_state, _, _, _, _ = self.env.step(Action.UP)
        assert next_state == 0, "Should stay at (0,0) when moving up at boundary"

        # Try to move left from (0,0)
        next_state, _, _, _, _ = self.env.step(Action.LEFT)
        assert next_state == 0, "Should stay at (0,0) when moving left at boundary"

    def test_goal_reached(self):
        """Test reaching the goal."""
        self.env.reset()

        # Move agent to goal
        goal_pos = self.env.goal_pos
        self.env.agent_pos = (goal_pos[0] - 1, goal_pos[1])

        next_state, reward, terminated, truncated, info = self.env.step(Action.DOWN)

        assert terminated == True, "Episode should terminate at goal"
        assert reward >= self.env.goal_reward + self.env.step_reward

    def test_pit_reached(self):
        """Test falling into pit."""
        if not self.env.pits:
            pytest.skip("No pits in this environment")

        self.env.reset()
        pit_pos = self.env.pits[0]

        # Move agent next to pit
        self.env.agent_pos = (pit_pos[0] - 1, pit_pos[1])
        _, reward, terminated, _, _ = self.env.step(Action.DOWN)

        assert terminated == True, "Episode should terminate at pit"
        assert reward <= self.env.pit_reward + self.env.step_reward

    def test_reward_collection(self):
        """Test reward collection."""
        if not self.env.reward_positions:
            pytest.skip("No rewards in this environment")

        self.env.reset()
        reward_pos = list(self.env.reward_positions.keys())[0]
        reward_value = self.env.reward_positions[reward_pos]

        # Move agent next to reward
        self.env.agent_pos = (reward_pos[0], reward_pos[1] - 1)
        _, reward, _, _, _ = self.env.step(Action.RIGHT)

        assert reward == self.env.step_reward + reward_value
        assert reward_pos in self.env.collected_rewards

        # Collecting again should not give reward
        self.env.agent_pos = (reward_pos[0], reward_pos[1] - 1)
        _, reward, _, _, _ = self.env.step(Action.RIGHT)
        assert reward == self.env.step_reward  # Only step reward

    def test_max_steps_truncation(self):
        """Test episode truncation at max steps."""
        self.env.max_steps = 10
        self.env.reset()

        for _ in range(15):
            _, _, terminated, truncated, _ = self.env.step(Action.RIGHT)
            if terminated or truncated:
                break

        assert truncated == True, "Episode should be truncated after max steps"

    def test_transition_model(self):
        """Test transition model structure."""
        P = self.env.get_transition_model()

        assert len(P) == self.env.n_states
        for s in range(self.env.n_states):
            assert s in P
            assert len(P[s]) == self.env.n_actions

            for a in range(self.env.n_actions):
                transitions = P[s][a]
                assert len(transitions) > 0

                # Check probability sums to 1
                prob_sum = sum(t[0] for t in transitions)
                assert abs(prob_sum - 1.0) < 1e-6, f"Probabilities should sum to 1, got {prob_sum}"

                # Check transition format
                for prob, next_s, reward, done in transitions:
                    assert 0 <= prob <= 1
                    assert 0 <= next_s < self.env.n_states
                    assert isinstance(done, bool)

    def test_pos_state_conversion(self):
        """Test position to state conversion."""
        for i in range(self.env.n_rows):
            for j in range(self.env.n_cols):
                state = self.env._pos_to_state((i, j))
                pos = self.env._state_to_pos(state)
                assert pos == (i, j), f"Conversion failed for ({i}, {j})"

    def test_deterministic_reproducibility(self):
        """Test that same seed gives same results."""
        env1 = create_default_gridworld('small', seed=42)
        env2 = create_default_gridworld('small', seed=42)

        state1, _ = env1.reset(seed=42)
        state2, _ = env2.reset(seed=42)
        assert state1 == state2

        actions = [1, 3, 1, 3, 1]
        for a in actions:
            s1, r1, t1, tr1, _ = env1.step(a)
            s2, r2, t2, tr2, _ = env2.step(a)
            assert s1 == s2
            assert r1 == r2
            assert t1 == t2

    def test_render_no_crash(self):
        """Test that render doesn't crash."""
        self.env.reset()
        try:
            self.env.render(mode='rgb_array')
        except Exception as e:
            pytest.fail(f"Render failed: {e}")
        finally:
            self.env.close()


class TestEnvironmentPresets:
    """Test environment presets."""

    @pytest.mark.parametrize("size", ['small', 'medium', 'large'])
    def test_preset_creation(self, size):
        """Test creating different sized environments."""
        env = create_default_gridworld(size)
        assert env is not None
        assert env.n_states > 0
        assert env.n_actions == 4

    def test_small_env(self):
        """Test small environment specifics."""
        env = create_default_gridworld('small')
        assert env.grid_size == (5, 5)
        assert env.n_states == 25

    def test_medium_env(self):
        """Test medium environment specifics."""
        env = create_default_gridworld('medium')
        assert env.grid_size == (8, 8)
        assert env.n_states == 64

    def test_large_env(self):
        """Test large environment specifics."""
        env = create_default_gridworld('large')
        assert env.grid_size == (12, 12)
        assert env.n_states == 144


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
