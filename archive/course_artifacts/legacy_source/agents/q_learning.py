"""
Q-Learning Agent (Temporal Difference)
AIE322 Advanced ML Final Project

Implements Q-Learning, a model-free, off-policy TD control algorithm.
Learns Q(s,a) directly from experience without requiring a model of the environment.

Algorithm:
    1. Initialize Q(s,a) arbitrarily
    2. For each episode:
       - Initialize state s
       - For each step:
         - Choose action a using policy derived from Q (e.g., epsilon-greedy)
         - Take action a, observe r, s'
         - Update: Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
         - s <- s'

Key Properties:
    - Off-policy: Learns optimal Q* regardless of exploration policy
    - Model-free: No transition model needed
    - Tabular: Stores Q-value for each (s,a) pair

Complexity: O(1) per update, O(|S| * |A|) space
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import time
import json
from collections import defaultdict


class QLearningAgent:
    """
    Q-Learning agent with epsilon-greedy exploration.

    This agent learns the optimal Q-function through temporal difference
    updates from sampled experience.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int = 42
    ):
        """
        Initialize Q-Learning agent.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Epsilon decay rate per episode
            seed: Random seed
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)
        self.seed_value = seed

        # Q-table: Q[s, a] = expected return
        self.Q = np.zeros((n_states, n_actions))

        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.epsilon_history = []
        self.td_errors = []
        self.q_value_history = []

        # State visitation counts (for analysis)
        self.state_visits = np.zeros(n_states)
        self.state_action_visits = np.zeros((n_states, n_actions))

    def get_action(self, state: int, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state
            training: Whether in training mode (enables exploration)

        Returns:
            Selected action
        """
        if training and self.rng.random() < self.epsilon:
            # Explore: random action
            return self.rng.integers(0, self.n_actions)
        else:
            # Exploit: greedy action
            return np.argmax(self.Q[state])

    def update(self, state: int, action: int, reward: float,
               next_state: int, done: bool) -> float:
        """
        Update Q-value using TD(0) update rule.

        Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended

        Returns:
            TD error for monitoring
        """
        # Update visitation counts
        self.state_visits[state] += 1
        self.state_action_visits[state, action] += 1

        # Compute TD target
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * np.max(self.Q[next_state])

        # Compute TD error
        td_error = td_target - self.Q[state, action]

        # Update Q-value
        self.Q[state, action] += self.alpha * td_error

        return td_error

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train(self, env, n_episodes: int = 1000, max_steps: int = 200,
              verbose: bool = True, log_interval: int = 100) -> Dict:
        """
        Train the agent on the environment.

        Args:
            env: Environment to train on
            n_episodes: Number of training episodes
            max_steps: Maximum steps per episode
            verbose: Whether to print progress
            log_interval: How often to log progress

        Returns:
            Training statistics dictionary
        """
        if verbose:
            print("=" * 60)
            print("Starting Q-Learning Training")
            print(f"Episodes: {n_episodes}, Max steps: {max_steps}")
            print(f"Alpha: {self.alpha}, Gamma: {self.gamma}")
            print(f"Epsilon: {self.epsilon} -> {self.epsilon_min}")
            print("=" * 60)

        start_time = time.time()

        for episode in range(n_episodes):
            state, _ = env.reset(seed=self.seed_value + episode)
            total_reward = 0
            episode_td_errors = []

            for step in range(max_steps):
                # Select action
                action = self.get_action(state, training=True)

                # Take action
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                # Update Q-value
                td_error = self.update(state, action, reward, next_state, done)
                episode_td_errors.append(abs(td_error))

                total_reward += reward
                state = next_state

                if done:
                    break

            # Record metrics
            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(step + 1)
            self.epsilon_history.append(self.epsilon)
            self.td_errors.append(np.mean(episode_td_errors) if episode_td_errors else 0)

            # Decay epsilon
            self.decay_epsilon()

            # Log progress
            if verbose and (episode + 1) % log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-log_interval:])
                avg_length = np.mean(self.episode_lengths[-log_interval:])
                avg_td = np.mean(self.td_errors[-log_interval:])
                print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}, "
                      f"Avg Length = {avg_length:.1f}, Epsilon = {self.epsilon:.4f}, "
                      f"Avg TD Error = {avg_td:.4f}")

            # Store Q-value snapshot periodically
            if (episode + 1) % (n_episodes // 10) == 0:
                self.q_value_history.append(self.Q.copy())

        total_time = time.time() - start_time

        stats = {
            'algorithm': 'Q-Learning',
            'n_episodes': n_episodes,
            'total_time': total_time,
            'final_epsilon': self.epsilon,
            'mean_reward_last_100': np.mean(self.episode_rewards[-100:]),
            'std_reward_last_100': np.std(self.episode_rewards[-100:]),
            'mean_length_last_100': np.mean(self.episode_lengths[-100:]),
            'alpha': self.alpha,
            'gamma': self.gamma
        }

        if verbose:
            print("\n" + "=" * 60)
            print("Training Complete!")
            print(f"Total time: {total_time:.2f}s")
            print(f"Mean reward (last 100): {stats['mean_reward_last_100']:.2f}")
            print("=" * 60)

        return stats

    def get_value_function(self) -> np.ndarray:
        """Return V(s) = max_a Q(s,a)."""
        return np.max(self.Q, axis=1)

    def get_policy(self) -> np.ndarray:
        """Return greedy policy."""
        return np.argmax(self.Q, axis=1)

    def get_q_values(self) -> np.ndarray:
        """Return Q-table."""
        return self.Q.copy()

    def evaluate_policy(self, env, n_episodes: int = 100, max_steps: int = 200,
                       seed: int = 42) -> Dict:
        """
        Evaluate the learned policy (no exploration).

        Args:
            env: Environment to evaluate on
            n_episodes: Number of evaluation episodes
            max_steps: Maximum steps per episode
            seed: Random seed

        Returns:
            Evaluation statistics
        """
        episode_rewards = []
        episode_lengths = []
        successes = 0

        for ep in range(n_episodes):
            state, _ = env.reset(seed=seed + ep)
            total_reward = 0

            for step in range(max_steps):
                action = self.get_action(state, training=False)
                next_state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                state = next_state

                if terminated:
                    if reward > 0:
                        successes += 1
                    break
                if truncated:
                    break

            episode_rewards.append(total_reward)
            episode_lengths.append(step + 1)

        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'success_rate': successes / n_episodes,
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths
        }

    def save(self, filepath: str):
        """Save agent to file."""
        data = {
            'n_states': self.n_states,
            'n_actions': self.n_actions,
            'alpha': self.alpha,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'epsilon_min': self.epsilon_min,
            'epsilon_decay': self.epsilon_decay,
            'Q': self.Q.tolist(),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'epsilon_history': self.epsilon_history,
            'state_visits': self.state_visits.tolist()
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str):
        """Load agent from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.Q = np.array(data['Q'])
        self.epsilon = data['epsilon']
        self.episode_rewards = data['episode_rewards']
        self.episode_lengths = data['episode_lengths']
        self.epsilon_history = data.get('epsilon_history', [])
        self.state_visits = np.array(data.get('state_visits', np.zeros(self.n_states)))


class SARSAAgent:
    """
    SARSA agent (State-Action-Reward-State-Action).

    On-policy TD control that learns Q^pi (the Q-function for the behavior policy)
    rather than Q* (the optimal Q-function).

    Update rule:
        Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s',a') - Q(s,a))

    Note: Uses the *actual* next action a' (chosen by policy) rather than max.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int = 42
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)
        self.seed_value = seed

        self.Q = np.zeros((n_states, n_actions))
        self.episode_rewards = []
        self.episode_lengths = []
        self.epsilon_history = []

    def get_action(self, state: int, training: bool = True) -> int:
        """Epsilon-greedy action selection."""
        if training and self.rng.random() < self.epsilon:
            return self.rng.integers(0, self.n_actions)
        return np.argmax(self.Q[state])

    def update(self, state: int, action: int, reward: float,
               next_state: int, next_action: int, done: bool) -> float:
        """
        SARSA update rule.

        Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s',a') - Q(s,a))
        """
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * self.Q[next_state, next_action]

        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

        return td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train(self, env, n_episodes: int = 1000, max_steps: int = 200,
              verbose: bool = True, log_interval: int = 100) -> Dict:
        """Train using SARSA."""
        if verbose:
            print("=" * 60)
            print("Starting SARSA Training")
            print("=" * 60)

        start_time = time.time()

        for episode in range(n_episodes):
            state, _ = env.reset(seed=self.seed_value + episode)
            action = self.get_action(state, training=True)
            total_reward = 0

            for step in range(max_steps):
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                # Choose next action BEFORE update (on-policy)
                next_action = self.get_action(next_state, training=True)

                # SARSA update
                self.update(state, action, reward, next_state, next_action, done)

                total_reward += reward
                state = next_state
                action = next_action

                if done:
                    break

            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(step + 1)
            self.epsilon_history.append(self.epsilon)
            self.decay_epsilon()

            if verbose and (episode + 1) % log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-log_interval:])
                print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}, "
                      f"Epsilon = {self.epsilon:.4f}")

        total_time = time.time() - start_time

        return {
            'algorithm': 'SARSA',
            'n_episodes': n_episodes,
            'total_time': total_time,
            'mean_reward_last_100': np.mean(self.episode_rewards[-100:])
        }

    def get_policy(self) -> np.ndarray:
        return np.argmax(self.Q, axis=1)

    def get_value_function(self) -> np.ndarray:
        return np.max(self.Q, axis=1)


if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from env.gridworld import create_default_gridworld

    print("Testing Q-Learning Agent...")

    env = create_default_gridworld('medium')

    agent = QLearningAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=42
    )

    stats = agent.train(env, n_episodes=1000, verbose=True)

    eval_stats = agent.evaluate_policy(env, n_episodes=100)
    print(f"\nEvaluation: Mean reward = {eval_stats['mean_reward']:.2f}, "
          f"Success rate = {eval_stats['success_rate']:.2%}")

    print("\nQ-Learning test complete!")
