import pytest

from rl_gridworld.env import Action, create_gridworld, validate_environment


class TestGridWorldEnv:
    """Test suite for GridWorld environment."""

    def setup_method(self):
        self.env = create_gridworld("small", seed=42)

    def test_reset(self):
        """Test environment reset."""
        state, info = self.env.reset()

        assert state == 0, "Initial state should be 0 (top-left)"
        assert 'pos' in info
        assert info['pos'] == (0, 0)
        assert self.env.done is False
        assert self.env.steps == 0

    def test_state_space(self):
        """Test state space dimensions."""
        n_states = self.env.get_state_space()
        assert n_states == 25

    def test_action_space(self):
        """Test action space."""
        n_actions = self.env.get_action_space()
        assert n_actions == 4

    def test_observation_contract(self):
        observation = self.env.observe()
        assert observation.shape == (self.env.get_observation_size(),)
        assert observation[: self.env.n_states].sum() == 1.0
        if self.env.reward_positions:
            assert observation[self.env.n_states :].sum() == len(self.env.reward_positions)

    def test_position_only_observation_contract(self):
        observation = self.env.observe(mode="position_only")
        assert observation.shape == (self.env.get_observation_size(mode="position_only"),)
        assert observation.sum() == 1.0

    def test_step_valid(self):
        """Test valid step transitions."""
        self.env.reset()

        next_state, reward, terminated, truncated, info = self.env.step(Action.RIGHT)
        assert next_state == 1
        assert reward == self.env.step_reward
        assert terminated is False

        next_state, reward, terminated, truncated, info = self.env.step(Action.DOWN)
        assert next_state == 1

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
        assert next_state == 0

        # Try to move left from (0,0)
        next_state, _, _, _, _ = self.env.step(Action.LEFT)
        assert next_state == 0

    def test_goal_reached(self):
        """Test reaching the goal."""
        self.env.reset()

        # Move agent to goal
        goal_pos = self.env.goal_pos
        self.env.agent_pos = (goal_pos[0] - 1, goal_pos[1])

        next_state, reward, terminated, truncated, info = self.env.step(Action.DOWN)

        assert terminated is True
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

        assert terminated is True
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
        reward_feature_index = self.env.reward_index[reward_pos]
        assert self.env.observe()[self.env.n_states + reward_feature_index] == 0.0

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

        assert truncated is True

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
                for prob, next_s, _reward, done in transitions:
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
        env1 = create_gridworld("small", seed=42)
        env2 = create_gridworld("small", seed=42)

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
        self.env.reset()
        image = self.env.render(mode="rgb_array")
        assert image.ndim == 3
        self.env.close()

    def test_validate_environment(self):
        validate_environment(self.env)


class TestEnvironmentPresets:
    """Test environment presets."""

    @pytest.mark.parametrize(
        "size",
        ["small", "medium", "large", "small_holdout", "medium_holdout"],
    )
    def test_preset_creation(self, size):
        """Test creating different sized environments."""
        env = create_gridworld(size)
        assert env is not None
        assert env.n_states > 0
        assert env.n_actions == 4

    def test_small_env(self):
        """Test small environment specifics."""
        env = create_gridworld("small")
        assert env.grid_size == (5, 5)
        assert env.n_states == 25

    def test_medium_env(self):
        """Test medium environment specifics."""
        env = create_gridworld("medium")
        assert env.grid_size == (8, 8)
        assert env.n_states == 64

    def test_large_env(self):
        """Test large environment specifics."""
        env = create_gridworld("large")
        assert env.grid_size == (12, 12)
        assert env.n_states == 144

    def test_medium_holdout_env(self):
        env = create_gridworld("medium_holdout")
        assert env.grid_size == (8, 8)
        validate_environment(env)
