"""
Training Script for All RL Algorithms
AIE322 Advanced ML Final Project

This script trains all required algorithms on the GridWorld environment
and saves results for comparison and analysis.

Usage:
    python train_all.py --env_size medium --seed 42 --output_dir results/

Algorithms trained:
    1. Value Iteration (Dynamic Programming)
    2. Q-Learning (Temporal Difference)
    3. REINFORCE (Policy Gradient)
    4. PPO + GAE (Bonus Extension)
"""

import sys
import os
import argparse
import json
import time
from datetime import datetime
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.gridworld import create_default_gridworld, GridWorldEnv
from agents.value_iteration import ValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce import REINFORCEAgent
from agents.ppo import PPOAgent


def setup_directories(output_dir: str) -> dict:
    """Create output directories."""
    dirs = {
        'root': output_dir,
        'models': os.path.join(output_dir, 'models'),
        'logs': os.path.join(output_dir, 'logs'),
        'figures': os.path.join(output_dir, 'figures'),
        'metrics': os.path.join(output_dir, 'metrics')
    }

    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    return dirs


def save_metrics(metrics: dict, filepath: str):
    """Save metrics to JSON file."""

    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        return obj

    with open(filepath, 'w') as f:
        json.dump(convert_numpy(metrics), f, indent=2)


def train_value_iteration(env, config: dict, dirs: dict) -> dict:
    """Train Value Iteration agent."""
    print("\n" + "="*60)
    print("Training Value Iteration (Dynamic Programming)")
    print("="*60)

    agent = ValueIterationAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        transition_model=env.get_transition_model(),
        gamma=config['gamma'],
        theta=config['theta']
    )

    train_stats = agent.train(verbose=True)

    # Evaluate
    eval_stats = agent.evaluate_policy(env, n_episodes=100)

    # Save model and metrics
    agent.save(os.path.join(dirs['models'], 'value_iteration.json'))

    metrics = {
        'train_stats': train_stats,
        'eval_stats': eval_stats,
        'delta_history': agent.delta_history,
        'value_function': agent.get_value_function().tolist(),
        'policy': agent.get_policy().tolist()
    }
    save_metrics(metrics, os.path.join(dirs['metrics'], 'value_iteration_metrics.json'))

    return {
        'agent': agent,
        'train_stats': train_stats,
        'eval_stats': eval_stats
    }


def train_q_learning(env, config: dict, dirs: dict) -> dict:
    """Train Q-Learning agent."""
    print("\n" + "="*60)
    print("Training Q-Learning (Temporal Difference)")
    print("="*60)

    agent = QLearningAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        alpha=config['alpha'],
        gamma=config['gamma'],
        epsilon=config['epsilon'],
        epsilon_min=config['epsilon_min'],
        epsilon_decay=config['epsilon_decay'],
        seed=config['seed']
    )

    train_stats = agent.train(
        env,
        n_episodes=config['n_episodes'],
        max_steps=config['max_steps'],
        verbose=True,
        log_interval=100
    )

    # Evaluate
    eval_stats = agent.evaluate_policy(env, n_episodes=100)

    # Save model and metrics
    agent.save(os.path.join(dirs['models'], 'q_learning.json'))

    metrics = {
        'train_stats': train_stats,
        'eval_stats': eval_stats,
        'episode_rewards': agent.episode_rewards,
        'episode_lengths': agent.episode_lengths,
        'epsilon_history': agent.epsilon_history,
        'td_errors': agent.td_errors,
        'state_visits': agent.state_visits.tolist(),
        'value_function': agent.get_value_function().tolist(),
        'policy': agent.get_policy().tolist()
    }
    save_metrics(metrics, os.path.join(dirs['metrics'], 'q_learning_metrics.json'))

    return {
        'agent': agent,
        'train_stats': train_stats,
        'eval_stats': eval_stats
    }


def train_reinforce(env, config: dict, dirs: dict) -> dict:
    """Train REINFORCE agent."""
    print("\n" + "="*60)
    print("Training REINFORCE (Policy Gradient)")
    print("="*60)

    agent = REINFORCEAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        lr=config['lr'],
        gamma=config['gamma'],
        hidden_size=config['hidden_size'],
        use_baseline=config['use_baseline'],
        entropy_coef=config['entropy_coef'],
        seed=config['seed']
    )

    train_stats = agent.train(
        env,
        n_episodes=config['n_episodes'],
        max_steps=config['max_steps'],
        verbose=True,
        log_interval=100
    )

    # Evaluate
    eval_stats = agent.evaluate_policy(env, n_episodes=100)

    # Save model and metrics
    agent.save(os.path.join(dirs['models'], 'reinforce.pt'))

    metrics = {
        'train_stats': train_stats,
        'eval_stats': eval_stats,
        'episode_rewards': agent.episode_rewards,
        'episode_lengths': agent.episode_lengths,
        'policy_losses': agent.policy_losses,
        'entropy_history': agent.entropy_history,
        'value_function': agent.get_value_function().tolist(),
        'policy': agent.get_policy().tolist()
    }
    save_metrics(metrics, os.path.join(dirs['metrics'], 'reinforce_metrics.json'))

    return {
        'agent': agent,
        'train_stats': train_stats,
        'eval_stats': eval_stats
    }


def train_ppo(env, config: dict, dirs: dict) -> dict:
    """Train PPO agent (Bonus Extension)."""
    print("\n" + "="*60)
    print("Training PPO + GAE (BONUS EXTENSION)")
    print("="*60)

    agent = PPOAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        lr=config['lr'],
        gamma=config['gamma'],
        gae_lambda=config['gae_lambda'],
        clip_epsilon=config['clip_epsilon'],
        n_epochs=config['n_epochs'],
        batch_size=config['batch_size'],
        hidden_size=config['hidden_size'],
        entropy_coef=config['entropy_coef'],
        seed=config['seed']
    )

    train_stats = agent.train(
        env,
        n_episodes=config['n_episodes'],
        max_steps=config['max_steps'],
        rollout_length=config['rollout_length'],
        verbose=True,
        log_interval=100
    )

    # Evaluate
    eval_stats = agent.evaluate_policy(env, n_episodes=100)

    # Save model and metrics
    agent.save(os.path.join(dirs['models'], 'ppo.pt'))

    metrics = {
        'train_stats': train_stats,
        'eval_stats': eval_stats,
        'episode_rewards': agent.episode_rewards,
        'episode_lengths': agent.episode_lengths,
        'policy_losses': agent.policy_losses,
        'value_losses': agent.value_losses,
        'entropy_history': agent.entropy_history,
        'clip_fractions': agent.clip_fractions,
        'value_function': agent.get_value_function().tolist(),
        'policy': agent.get_policy().tolist()
    }
    save_metrics(metrics, os.path.join(dirs['metrics'], 'ppo_metrics.json'))

    return {
        'agent': agent,
        'train_stats': train_stats,
        'eval_stats': eval_stats
    }


def main():
    parser = argparse.ArgumentParser(description='Train all RL algorithms')
    parser.add_argument('--env_size', type=str, default='medium',
                       choices=['small', 'medium', 'large'],
                       help='Environment size')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory')
    parser.add_argument('--n_episodes', type=int, default=1000,
                       help='Number of training episodes')
    parser.add_argument('--skip_ppo', action='store_true',
                       help='Skip PPO training')

    args = parser.parse_args()

    # Create directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    dirs = setup_directories(output_dir)

    print("="*60)
    print("AIE322 Advanced ML - RL Game from Scratch")
    print("="*60)
    print(f"Environment: GridWorld ({args.env_size})")
    print(f"Seed: {args.seed}")
    print(f"Output: {output_dir}")
    print("="*60)

    # Create environment
    env = create_default_gridworld(args.env_size, seed=args.seed)

    # Configuration for each algorithm
    configs = {
        'value_iteration': {
            'gamma': 0.99,
            'theta': 1e-6
        },
        'q_learning': {
            'alpha': 0.1,
            'gamma': 0.99,
            'epsilon': 1.0,
            'epsilon_min': 0.01,
            'epsilon_decay': 0.995,
            'n_episodes': args.n_episodes,
            'max_steps': 200,
            'seed': args.seed
        },
        'reinforce': {
            'lr': 0.001,
            'gamma': 0.99,
            'hidden_size': 64,
            'use_baseline': True,
            'entropy_coef': 0.01,
            'n_episodes': args.n_episodes,
            'max_steps': 200,
            'seed': args.seed
        },
        'ppo': {
            'lr': 3e-4,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'n_epochs': 10,
            'batch_size': 64,
            'hidden_size': 64,
            'entropy_coef': 0.01,
            'rollout_length': 128,
            'n_episodes': args.n_episodes,
            'max_steps': 200,
            'seed': args.seed
        }
    }

    # Save configurations
    save_metrics(configs, os.path.join(dirs['root'], 'configs.json'))

    # Train all algorithms
    results = {}

    # 1. Value Iteration (DP)
    results['value_iteration'] = train_value_iteration(env, configs['value_iteration'], dirs)

    # 2. Q-Learning (TD)
    results['q_learning'] = train_q_learning(env, configs['q_learning'], dirs)

    # 3. REINFORCE (Policy Gradient)
    results['reinforce'] = train_reinforce(env, configs['reinforce'], dirs)

    # 4. PPO + GAE (Bonus)
    if not args.skip_ppo:
        results['ppo'] = train_ppo(env, configs['ppo'], dirs)

    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)

    summary = []
    for name, result in results.items():
        eval_stats = result['eval_stats']
        train_time = result['train_stats']['total_time']
        summary.append({
            'algorithm': name,
            'mean_reward': eval_stats['mean_reward'],
            'success_rate': eval_stats['success_rate'],
            'training_time': train_time
        })
        print(f"{name:20s} | Mean Reward: {eval_stats['mean_reward']:8.2f} | "
              f"Success: {eval_stats['success_rate']:6.2%} | Time: {train_time:6.2f}s")

    print("="*60)

    # Save summary
    save_metrics(summary, os.path.join(dirs['root'], 'summary.json'))

    print(f"\nResults saved to: {output_dir}")

    return results


if __name__ == '__main__':
    main()
