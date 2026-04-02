"""
Configuration file for RL Game from Scratch
AIE322 Advanced ML Final Project

Central configuration for all hyperparameters and settings.
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional


@dataclass
class EnvironmentConfig:
    """Configuration for GridWorld environment."""
    size: str = 'medium'  # 'small', 'medium', 'large'
    grid_size: Tuple[int, int] = (8, 8)
    start_pos: Tuple[int, int] = (0, 0)
    goal_pos: Tuple[int, int] = (7, 7)

    # Reward structure
    step_reward: float = -0.04
    goal_reward: float = 10.0
    pit_reward: float = -5.0
    reward_value: float = 1.0

    # Episode settings
    max_steps: int = 200

    # Stochasticity
    stochastic: bool = False
    slip_prob: float = 0.1


@dataclass
class ValueIterationConfig:
    """Configuration for Value Iteration agent."""
    gamma: float = 0.99  # Discount factor
    theta: float = 1e-6  # Convergence threshold
    max_iterations: int = 1000


@dataclass
class QLearningConfig:
    """Configuration for Q-Learning agent."""
    alpha: float = 0.1  # Learning rate
    gamma: float = 0.99  # Discount factor

    # Exploration
    epsilon: float = 1.0  # Initial exploration rate
    epsilon_min: float = 0.01  # Minimum exploration rate
    epsilon_decay: float = 0.995  # Decay rate per episode

    # Training
    n_episodes: int = 1000
    max_steps: int = 200


@dataclass
class REINFORCEConfig:
    """Configuration for REINFORCE agent."""
    lr: float = 0.001  # Learning rate
    gamma: float = 0.99  # Discount factor

    # Network architecture
    hidden_size: int = 64

    # Baseline
    use_baseline: bool = True
    baseline_lr: float = 0.001

    # Regularization
    entropy_coef: float = 0.01

    # Training
    n_episodes: int = 1000
    max_steps: int = 200


@dataclass
class PPOConfig:
    """Configuration for PPO agent (Bonus Extension)."""
    lr: float = 3e-4  # Learning rate
    gamma: float = 0.99  # Discount factor

    # GAE parameters
    gae_lambda: float = 0.95  # Lambda for GAE (0=TD, 1=MC)

    # PPO specific
    clip_epsilon: float = 0.2  # Clipping parameter
    n_epochs: int = 10  # Update epochs per rollout
    batch_size: int = 64  # Mini-batch size

    # Network architecture
    hidden_size: int = 64

    # Regularization
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Rollout
    rollout_length: int = 128

    # Training
    n_episodes: int = 1000
    max_steps: int = 200


@dataclass
class ExperimentConfig:
    """Configuration for experiments."""
    seed: int = 42
    n_eval_episodes: int = 100

    # Output directories
    output_dir: str = 'results'
    models_dir: str = 'results/models'
    logs_dir: str = 'results/logs'
    figures_dir: str = 'results/figures'

    # Logging
    log_interval: int = 100
    save_interval: int = 500


@dataclass
class Config:
    """Master configuration."""
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    value_iteration: ValueIterationConfig = field(default_factory=ValueIterationConfig)
    q_learning: QLearningConfig = field(default_factory=QLearningConfig)
    reinforce: REINFORCEConfig = field(default_factory=REINFORCEConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)


# Default configuration instance
default_config = Config()


def get_config(preset: str = 'default') -> Config:
    """
    Get configuration preset.

    Args:
        preset: 'default', 'fast' (for quick testing), 'thorough' (for best results)

    Returns:
        Configuration object
    """
    config = Config()

    if preset == 'fast':
        # Quick testing configuration
        config.q_learning.n_episodes = 200
        config.reinforce.n_episodes = 200
        config.ppo.n_episodes = 200
        config.experiment.log_interval = 50

    elif preset == 'thorough':
        # Best results configuration
        config.q_learning.n_episodes = 2000
        config.reinforce.n_episodes = 2000
        config.ppo.n_episodes = 2000
        config.ppo.n_epochs = 15
        config.experiment.n_eval_episodes = 200

    return config


# Environment presets
ENV_PRESETS = {
    'small': {
        'grid_size': (5, 5),
        'start_pos': (0, 0),
        'goal_pos': (4, 4),
        'walls': [(1, 1), (2, 2), (1, 3)],
        'rewards': {(0, 4): 0.5, (2, 0): 0.5},
        'pits': [(3, 1)],
    },
    'medium': {
        'grid_size': (8, 8),
        'start_pos': (0, 0),
        'goal_pos': (7, 7),
        'walls': [(1, 2), (2, 2), (3, 2), (5, 4), (5, 5), (5, 6), (2, 5), (2, 6)],
        'rewards': {(0, 7): 1.0, (3, 4): 0.5, (6, 1): 0.5, (4, 7): 0.5},
        'pits': [(4, 3), (6, 5)],
    },
    'large': {
        'grid_size': (12, 12),
        'start_pos': (0, 0),
        'goal_pos': (11, 11),
        'walls': [
            (1, 3), (2, 3), (3, 3), (4, 3),
            (6, 1), (6, 2), (6, 3),
            (3, 6), (3, 7), (3, 8),
            (7, 7), (8, 7), (9, 7),
            (5, 10), (6, 10), (7, 10)
        ],
        'rewards': {
            (0, 11): 1.0, (5, 5): 0.5, (8, 2): 0.5,
            (10, 5): 0.5, (2, 9): 0.5, (9, 9): 1.0
        },
        'pits': [(4, 5), (8, 4), (10, 8)],
    },
    'sparse': {
        'grid_size': (10, 10),
        'start_pos': (0, 0),
        'goal_pos': (9, 9),
        'walls': [
            (2, 0), (2, 1), (2, 2), (2, 3), (2, 4),
            (4, 5), (4, 6), (4, 7), (4, 8), (4, 9),
            (6, 0), (6, 1), (6, 2), (6, 3), (6, 4),
            (8, 5), (8, 6), (8, 7), (8, 8)
        ],
        'rewards': {},  # No intermediate rewards
        'pits': [],
        'step_reward': -0.01,
        'max_steps': 500
    }
}


if __name__ == '__main__':
    # Print default configuration
    config = get_config('default')

    print("=" * 60)
    print("Default Configuration")
    print("=" * 60)

    print("\nEnvironment:")
    for k, v in vars(config.env).items():
        print(f"  {k}: {v}")

    print("\nValue Iteration:")
    for k, v in vars(config.value_iteration).items():
        print(f"  {k}: {v}")

    print("\nQ-Learning:")
    for k, v in vars(config.q_learning).items():
        print(f"  {k}: {v}")

    print("\nREINFORCE:")
    for k, v in vars(config.reinforce).items():
        print(f"  {k}: {v}")

    print("\nPPO:")
    for k, v in vars(config.ppo).items():
        print(f"  {k}: {v}")

    print("\nExperiment:")
    for k, v in vars(config.experiment).items():
        print(f"  {k}: {v}")
