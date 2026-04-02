from __future__ import annotations

from pathlib import Path

from rl_gridworld.agents import (
    A2CAgent,
    DQNAgent,
    PPOAgent,
    QLearningAgent,
    REINFORCEAgent,
    ValueIterationAgent,
)
from rl_gridworld.env import create_gridworld


def test_value_iteration_smoke(tmp_path: Path) -> None:
    env = create_gridworld("small", seed=3)
    agent = ValueIterationAgent(
        env.get_state_space(),
        env.get_action_space(),
        env.get_transition_model(),
    )
    stats = agent.train()
    assert stats["iterations"] > 0
    evaluation = agent.evaluate_policy(env, n_episodes=3)
    assert "mean_reward" in evaluation

    model_path = tmp_path / "value_iteration.json"
    agent.save(model_path)
    restored = ValueIterationAgent(
        env.get_state_space(),
        env.get_action_space(),
        env.get_transition_model(),
    )
    restored.load(model_path)
    assert restored.get_policy().shape == agent.get_policy().shape


def test_q_learning_smoke(tmp_path: Path) -> None:
    env = create_gridworld("small", seed=7)
    agent = QLearningAgent(env.get_state_space(), env.get_action_space(), seed=7)
    stats = agent.train(env, n_episodes=20, max_steps=40)
    assert stats["n_episodes"] == 20
    evaluation = agent.evaluate_policy(env, n_episodes=3)
    assert "success_rate" in evaluation

    model_path = tmp_path / "q_learning.json"
    agent.save(model_path)
    restored = QLearningAgent(env.get_state_space(), env.get_action_space(), seed=7)
    restored.load(model_path)
    assert restored.get_policy().shape == agent.get_policy().shape


def test_dqn_smoke(tmp_path: Path) -> None:
    env = create_gridworld("small", seed=7)
    agent = DQNAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        seed=7,
        hidden_size=64,
        batch_size=16,
        replay_capacity=256,
        min_replay_size=32,
        target_update_interval=10,
    )
    stats = agent.train(env, n_episodes=20, max_steps=40)
    assert stats["n_episodes"] == 20
    evaluation = agent.evaluate_policy(env, n_episodes=3)
    assert "success_rate" in evaluation

    model_path = tmp_path / "dqn.pt"
    agent.save(model_path)
    restored = DQNAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        seed=7,
        hidden_size=64,
        batch_size=16,
        replay_capacity=256,
        min_replay_size=32,
        target_update_interval=10,
    )
    restored.load(model_path)
    assert restored.get_policy().shape == agent.get_policy().shape


def test_dqn_prioritized_nstep_smoke() -> None:
    env = create_gridworld("small", seed=5)
    agent = DQNAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(mode="position_only"),
        observation_mode="position_only",
        seed=5,
        hidden_size=32,
        batch_size=16,
        replay_capacity=256,
        min_replay_size=32,
        target_update_interval=10,
        prioritized_replay=True,
        n_step=3,
    )
    stats = agent.train(env, n_episodes=15, max_steps=40)
    assert stats["prioritized_replay"] is True
    assert stats["n_step"] == 3


def test_policy_gradient_smoke(tmp_path: Path) -> None:
    env = create_gridworld("small", seed=9)

    reinforce = REINFORCEAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        hidden_size=32,
        seed=9,
    )
    reinforce.train(env, n_episodes=8, max_steps=40)
    reinforce_path = tmp_path / "reinforce.pt"
    reinforce.save(reinforce_path)
    reinforce_restored = REINFORCEAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        hidden_size=32,
        seed=9,
    )
    reinforce_restored.load(reinforce_path)
    assert reinforce_restored.get_policy().shape == reinforce.get_policy().shape

    a2c = A2CAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        hidden_size=32,
        seed=9,
        rollout_length=16,
    )
    a2c.train(env, n_episodes=10, max_steps=40)
    a2c_path = tmp_path / "a2c.pt"
    a2c.save(a2c_path)
    a2c_restored = A2CAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        hidden_size=32,
        seed=9,
        rollout_length=16,
    )
    a2c_restored.load(a2c_path)
    assert a2c_restored.get_policy().shape == a2c.get_policy().shape

    ppo = PPOAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        hidden_size=32,
        seed=9,
        batch_size=16,
    )
    ppo.train(env, n_episodes=8, max_steps=40, rollout_length=16)
    ppo_path = tmp_path / "ppo.pt"
    ppo.save(ppo_path)
    ppo_restored = PPOAgent(
        env.get_state_space(),
        env.get_action_space(),
        observation_size=env.get_observation_size(),
        hidden_size=32,
        seed=9,
        batch_size=16,
    )
    ppo_restored.load(ppo_path)
    assert ppo_restored.get_policy().shape == ppo.get_policy().shape
