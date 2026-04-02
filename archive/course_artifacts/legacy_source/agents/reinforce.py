"""
REINFORCE Agent (Policy Gradient)
AIE322 Advanced ML Final Project

Implements REINFORCE, a Monte Carlo policy gradient algorithm.
Learns a parameterized policy directly without learning a value function.

Algorithm:
    1. Initialize policy parameters theta
    2. For each episode:
       - Generate trajectory tau = (s0, a0, r1, ..., sT) using pi_theta
       - For each step t in trajectory:
         - Compute return G_t = sum_{k=t}^T gamma^(k-t) * r_k
         - Update: theta <- theta + alpha * grad(log pi_theta(a_t|s_t)) * G_t

Key Properties:
    - Model-free: No transition model needed
    - On-policy: Must generate new samples after each update
    - High variance: Uses full returns (Monte Carlo)
    - Can add baseline to reduce variance

Implements both tabular (softmax) and neural network policies.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import time
import json


class PolicyNetwork(nn.Module):
    """
    Neural network for policy approximation.

    Input: State (one-hot encoded or features)
    Output: Action probabilities (softmax)
    """

    def __init__(self, n_states: int, n_actions: int, hidden_size: int = 64):
        super().__init__()

        self.fc1 = nn.Linear(n_states, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning action probabilities."""
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.softmax(self.fc3(x), dim=-1)
        return x


class ValueNetwork(nn.Module):
    """
    Neural network for value function approximation (baseline).

    Input: State
    Output: State value V(s)
    """

    def __init__(self, n_states: int, hidden_size: int = 64):
        super().__init__()

        self.fc1 = nn.Linear(n_states, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning state value."""
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class REINFORCEAgent:
    """
    REINFORCE agent with optional baseline.

    Uses Monte Carlo returns and policy gradient theorem to learn
    a parameterized policy.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr: float = 0.001,
        gamma: float = 0.99,
        hidden_size: int = 64,
        use_baseline: bool = True,
        baseline_lr: float = 0.001,
        entropy_coef: float = 0.01,
        seed: int = 42,
        device: str = None
    ):
        """
        Initialize REINFORCE agent.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            lr: Policy learning rate
            gamma: Discount factor
            hidden_size: Hidden layer size
            use_baseline: Whether to use a value baseline
            baseline_lr: Baseline learning rate
            entropy_coef: Entropy bonus coefficient (for exploration)
            seed: Random seed
            device: Device to use ('cpu' or 'cuda')
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.use_baseline = use_baseline
        self.entropy_coef = entropy_coef

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Set seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)

        # Policy network
        self.policy = PolicyNetwork(n_states, n_actions, hidden_size).to(self.device)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # Baseline (value) network
        if use_baseline:
            self.baseline = ValueNetwork(n_states, hidden_size).to(self.device)
            self.baseline_optimizer = optim.Adam(self.baseline.parameters(), lr=baseline_lr)
        else:
            self.baseline = None

        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.policy_losses = []
        self.baseline_losses = []
        self.entropy_history = []

    def _state_to_tensor(self, state: int) -> torch.Tensor:
        """Convert state index to one-hot tensor."""
        one_hot = np.zeros(self.n_states, dtype=np.float32)
        one_hot[state] = 1.0
        return torch.tensor(one_hot, device=self.device).unsqueeze(0)

    def get_action(self, state: int, training: bool = True) -> Tuple[int, torch.Tensor]:
        """
        Sample action from policy.

        Args:
            state: Current state
            training: Whether in training mode

        Returns:
            action: Sampled action
            log_prob: Log probability of the action
        """
        state_tensor = self._state_to_tensor(state)

        with torch.no_grad() if not training else torch.enable_grad():
            action_probs = self.policy(state_tensor)

        if training:
            # Sample from distribution
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob
        else:
            # Greedy action
            return torch.argmax(action_probs).item(), None

    def compute_returns(self, rewards: List[float]) -> torch.Tensor:
        """
        Compute discounted returns for each timestep.

        G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
        """
        returns = []
        G = 0

        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)

        # Normalize returns (reduces variance)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        return returns

    def update(self, states: List[int], actions: List[int],
               rewards: List[float], log_probs: List[torch.Tensor]) -> Dict:
        """
        Update policy (and baseline) using collected trajectory.

        Args:
            states: List of states visited
            actions: List of actions taken
            rewards: List of rewards received
            log_probs: List of log probabilities

        Returns:
            Dictionary of losses
        """
        # Compute returns
        returns = self.compute_returns(rewards)

        # Compute baseline values if using baseline
        if self.use_baseline:
            state_tensors = torch.cat([self._state_to_tensor(s) for s in states])
            values = self.baseline(state_tensors).squeeze()

            # Compute advantages
            advantages = returns - values.detach()

            # Update baseline
            baseline_loss = F.mse_loss(values, returns)
            self.baseline_optimizer.zero_grad()
            baseline_loss.backward()
            self.baseline_optimizer.step()

            self.baseline_losses.append(baseline_loss.item())
        else:
            advantages = returns

        # Policy gradient loss
        log_probs_tensor = torch.stack(log_probs)
        policy_loss = -(log_probs_tensor * advantages).mean()

        # Compute entropy bonus
        state_tensors = torch.cat([self._state_to_tensor(s) for s in states])
        action_probs = self.policy(state_tensors)
        entropy = -(action_probs * torch.log(action_probs + 1e-8)).sum(dim=-1).mean()

        # Total loss with entropy bonus
        total_loss = policy_loss - self.entropy_coef * entropy

        # Update policy
        self.policy_optimizer.zero_grad()
        total_loss.backward()
        self.policy_optimizer.step()

        self.policy_losses.append(policy_loss.item())
        self.entropy_history.append(entropy.item())

        return {
            'policy_loss': policy_loss.item(),
            'baseline_loss': self.baseline_losses[-1] if self.use_baseline else 0,
            'entropy': entropy.item()
        }

    def train(self, env, n_episodes: int = 1000, max_steps: int = 200,
              verbose: bool = True, log_interval: int = 100) -> Dict:
        """
        Train the agent.

        Args:
            env: Environment to train on
            n_episodes: Number of episodes
            max_steps: Maximum steps per episode
            verbose: Whether to print progress
            log_interval: How often to log

        Returns:
            Training statistics
        """
        if verbose:
            print("=" * 60)
            print("Starting REINFORCE Training")
            print(f"Episodes: {n_episodes}, Max steps: {max_steps}")
            print(f"LR: {self.lr}, Gamma: {self.gamma}")
            print(f"Baseline: {self.use_baseline}, Entropy coef: {self.entropy_coef}")
            print(f"Device: {self.device}")
            print("=" * 60)

        start_time = time.time()

        for episode in range(n_episodes):
            state, _ = env.reset(seed=episode)

            states = []
            actions = []
            rewards = []
            log_probs = []

            # Collect trajectory
            for step in range(max_steps):
                action, log_prob = self.get_action(state, training=True)

                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                states.append(state)
                actions.append(action)
                rewards.append(reward)
                log_probs.append(log_prob)

                state = next_state

                if done:
                    break

            # Record metrics
            total_reward = sum(rewards)
            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(len(rewards))

            # Update policy
            if len(states) > 0:
                self.update(states, actions, rewards, log_probs)

            # Log progress
            if verbose and (episode + 1) % log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-log_interval:])
                avg_length = np.mean(self.episode_lengths[-log_interval:])
                avg_entropy = np.mean(self.entropy_history[-log_interval:]) if self.entropy_history else 0
                print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}, "
                      f"Avg Length = {avg_length:.1f}, Entropy = {avg_entropy:.4f}")

        total_time = time.time() - start_time

        stats = {
            'algorithm': 'REINFORCE',
            'n_episodes': n_episodes,
            'total_time': total_time,
            'mean_reward_last_100': np.mean(self.episode_rewards[-100:]),
            'std_reward_last_100': np.std(self.episode_rewards[-100:]),
            'use_baseline': self.use_baseline,
            'lr': self.lr,
            'gamma': self.gamma
        }

        if verbose:
            print("\n" + "=" * 60)
            print("Training Complete!")
            print(f"Total time: {total_time:.2f}s")
            print(f"Mean reward (last 100): {stats['mean_reward_last_100']:.2f}")
            print("=" * 60)

        return stats

    def get_policy_probs(self) -> np.ndarray:
        """Get action probabilities for all states."""
        policy_probs = np.zeros((self.n_states, self.n_actions))

        self.policy.eval()
        with torch.no_grad():
            for s in range(self.n_states):
                state_tensor = self._state_to_tensor(s)
                probs = self.policy(state_tensor).cpu().numpy()[0]
                policy_probs[s] = probs

        return policy_probs

    def get_policy(self) -> np.ndarray:
        """Get greedy policy."""
        policy_probs = self.get_policy_probs()
        return np.argmax(policy_probs, axis=1)

    def get_value_function(self) -> np.ndarray:
        """Get value function from baseline (if available)."""
        if not self.use_baseline:
            return np.zeros(self.n_states)

        values = np.zeros(self.n_states)
        self.baseline.eval()

        with torch.no_grad():
            for s in range(self.n_states):
                state_tensor = self._state_to_tensor(s)
                values[s] = self.baseline(state_tensor).cpu().numpy().item()

        return values

    def evaluate_policy(self, env, n_episodes: int = 100, max_steps: int = 200,
                       seed: int = 42) -> Dict:
        """Evaluate the learned policy."""
        episode_rewards = []
        episode_lengths = []
        successes = 0

        self.policy.eval()

        for ep in range(n_episodes):
            state, _ = env.reset(seed=seed + ep)
            total_reward = 0

            for step in range(max_steps):
                action, _ = self.get_action(state, training=False)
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
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'baseline_state_dict': self.baseline.state_dict() if self.use_baseline else None,
            'n_states': self.n_states,
            'n_actions': self.n_actions,
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
        }, filepath)

    def load(self, filepath: str):
        """Load agent from file."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        if self.use_baseline and checkpoint['baseline_state_dict']:
            self.baseline.load_state_dict(checkpoint['baseline_state_dict'])
        self.episode_rewards = checkpoint['episode_rewards']
        self.episode_lengths = checkpoint['episode_lengths']


class ActorCriticAgent:
    """
    Actor-Critic agent using TD(0) updates.

    Combines policy gradient (actor) with value function (critic).
    Uses TD error as advantage estimate for lower variance than REINFORCE.

    Update rules:
        - Critic: V(s) <- V(s) + alpha_c * delta
        - Actor: theta <- theta + alpha_a * grad(log pi(a|s)) * delta

    where delta = r + gamma * V(s') - V(s) is the TD error.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        actor_lr: float = 0.001,
        critic_lr: float = 0.01,
        gamma: float = 0.99,
        hidden_size: int = 64,
        entropy_coef: float = 0.01,
        seed: int = 42,
        device: str = None
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Actor (policy network)
        self.actor = PolicyNetwork(n_states, n_actions, hidden_size).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        # Critic (value network)
        self.critic = ValueNetwork(n_states, hidden_size).to(self.device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.episode_rewards = []
        self.episode_lengths = []
        self.actor_losses = []
        self.critic_losses = []

    def _state_to_tensor(self, state: int) -> torch.Tensor:
        one_hot = np.zeros(self.n_states, dtype=np.float32)
        one_hot[state] = 1.0
        return torch.tensor(one_hot, device=self.device).unsqueeze(0)

    def get_action(self, state: int, training: bool = True) -> Tuple[int, torch.Tensor]:
        state_tensor = self._state_to_tensor(state)

        with torch.no_grad() if not training else torch.enable_grad():
            action_probs = self.actor(state_tensor)

        if training:
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob
        else:
            return torch.argmax(action_probs).item(), None

    def update(self, state: int, action: int, reward: float,
               next_state: int, done: bool, log_prob: torch.Tensor) -> Dict:
        """Single-step Actor-Critic update using TD error."""
        state_tensor = self._state_to_tensor(state)
        next_state_tensor = self._state_to_tensor(next_state)

        # Compute TD error
        value = self.critic(state_tensor)
        with torch.no_grad():
            next_value = self.critic(next_state_tensor) if not done else torch.tensor([[0.0]], device=self.device)

        td_target = reward + self.gamma * next_value
        td_error = td_target - value

        # Update critic
        critic_loss = td_error.pow(2).mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Update actor
        actor_loss = -log_prob * td_error.detach()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'td_error': td_error.item()
        }

    def train(self, env, n_episodes: int = 1000, max_steps: int = 200,
              verbose: bool = True, log_interval: int = 100) -> Dict:
        """Train using Actor-Critic."""
        if verbose:
            print("=" * 60)
            print("Starting Actor-Critic Training")
            print("=" * 60)

        start_time = time.time()

        for episode in range(n_episodes):
            state, _ = env.reset(seed=episode)
            total_reward = 0

            for step in range(max_steps):
                action, log_prob = self.get_action(state, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                self.update(state, action, reward, next_state, done, log_prob)

                total_reward += reward
                state = next_state

                if done:
                    break

            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(step + 1)

            if verbose and (episode + 1) % log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-log_interval:])
                print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}")

        total_time = time.time() - start_time

        return {
            'algorithm': 'Actor-Critic',
            'n_episodes': n_episodes,
            'total_time': total_time,
            'mean_reward_last_100': np.mean(self.episode_rewards[-100:])
        }

    def get_policy(self) -> np.ndarray:
        policy_probs = np.zeros((self.n_states, self.n_actions))
        self.actor.eval()
        with torch.no_grad():
            for s in range(self.n_states):
                state_tensor = self._state_to_tensor(s)
                probs = self.actor(state_tensor).cpu().numpy()[0]
                policy_probs[s] = probs
        return np.argmax(policy_probs, axis=1)

    def get_value_function(self) -> np.ndarray:
        values = np.zeros(self.n_states)
        self.critic.eval()
        with torch.no_grad():
            for s in range(self.n_states):
                state_tensor = self._state_to_tensor(s)
                values[s] = self.critic(state_tensor).cpu().numpy().item()
        return values

    def evaluate_policy(self, env, n_episodes: int = 100, max_steps: int = 200,
                       seed: int = 42) -> Dict:
        """Evaluate the learned policy."""
        episode_rewards = []
        episode_lengths = []
        successes = 0

        self.actor.eval()
        self.critic.eval()

        for ep in range(n_episodes):
            state, _ = env.reset(seed=seed + ep)
            total_reward = 0

            for step in range(max_steps):
                action, _ = self.get_action(state, training=False)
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


if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from env.gridworld import create_default_gridworld

    print("Testing REINFORCE Agent...")

    env = create_default_gridworld('medium')

    agent = REINFORCEAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        lr=0.001,
        gamma=0.99,
        use_baseline=True,
        entropy_coef=0.01,
        seed=42
    )

    stats = agent.train(env, n_episodes=1000, verbose=True)

    eval_stats = agent.evaluate_policy(env, n_episodes=100)
    print(f"\nEvaluation: Mean reward = {eval_stats['mean_reward']:.2f}, "
          f"Success rate = {eval_stats['success_rate']:.2%}")

    print("\nREINFORCE test complete!")
