"""
PPO Agent with GAE (Proximal Policy Optimization with Generalized Advantage Estimation)
AIE322 Advanced ML Final Project - BONUS EXTENSION

Implements PPO, a state-of-the-art policy gradient method that uses:
1. Clipped objective to prevent large policy updates
2. GAE (Generalized Advantage Estimation) for lower variance advantages
3. Multiple epochs of updates per batch of experience

PPO Key Ideas:
    - Clipped surrogate objective: L^CLIP = min(r(θ)A, clip(r(θ), 1-ε, 1+ε)A)
    - r(θ) = π_θ(a|s) / π_θ_old(a|s) is the probability ratio
    - Clipping prevents the policy from changing too much in one update

GAE (Generalized Advantage Estimation):
    - A^GAE(γ,λ) = sum_{l=0}^∞ (γλ)^l δ_{t+l}
    - δ_t = r_t + γV(s_{t+1}) - V(s_t) is the TD error
    - λ controls bias-variance tradeoff (λ=0 is TD, λ=1 is MC)

References:
    - Schulman et al. "Proximal Policy Optimization Algorithms" (2017)
    - Schulman et al. "High-Dimensional Continuous Control Using GAE" (2016)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import time
from collections import deque


class ActorCriticNetwork(nn.Module):
    """
    Shared network for actor (policy) and critic (value function).

    Architecture:
        - Shared feature layers
        - Separate heads for policy and value
    """

    def __init__(self, n_states: int, n_actions: int, hidden_size: int = 64):
        super().__init__()

        # Shared layers
        self.shared = nn.Sequential(
            nn.Linear(n_states, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh()
        )

        # Actor head (policy)
        self.actor = nn.Linear(hidden_size, n_actions)

        # Critic head (value)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns:
            action_probs: Softmax action probabilities
            value: State value estimate
        """
        features = self.shared(x)
        action_logits = self.actor(features)
        action_probs = F.softmax(action_logits, dim=-1)
        value = self.critic(features)
        return action_probs, value

    def get_action_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Get only action probabilities."""
        features = self.shared(x)
        return F.softmax(self.actor(features), dim=-1)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """Get only state value."""
        features = self.shared(x)
        return self.critic(features)


class RolloutBuffer:
    """
    Buffer for storing rollout experiences.

    Stores: states, actions, rewards, dones, log_probs, values
    """

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def add(self, state: int, action: int, reward: float, done: bool,
            log_prob: float, value: float):
        """Add a transition to the buffer."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        """Clear the buffer."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def __len__(self):
        return len(self.states)


class PPOAgent:
    """
    PPO Agent with Generalized Advantage Estimation.

    This is a bonus extension implementing state-of-the-art policy gradient
    methods for improved sample efficiency and training stability.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        n_epochs: int = 10,
        batch_size: int = 64,
        hidden_size: int = 64,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        seed: int = 42,
        device: str = None
    ):
        """
        Initialize PPO agent.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            lr: Learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda parameter (0=TD, 1=MC)
            clip_epsilon: PPO clipping parameter
            n_epochs: Number of update epochs per rollout
            batch_size: Mini-batch size for updates
            hidden_size: Hidden layer size
            entropy_coef: Entropy bonus coefficient
            value_coef: Value loss coefficient
            max_grad_norm: Maximum gradient norm for clipping
            seed: Random seed
            device: Device ('cpu' or 'cuda')
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        # Device setup
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Set seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)

        # Actor-Critic network
        self.network = ActorCriticNetwork(n_states, n_actions, hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

        # Rollout buffer
        self.buffer = RolloutBuffer()

        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.policy_losses = []
        self.value_losses = []
        self.entropy_history = []
        self.clip_fractions = []
        self.approx_kl_history = []

    def _state_to_tensor(self, state: int) -> torch.Tensor:
        """Convert state index to one-hot tensor."""
        one_hot = np.zeros(self.n_states, dtype=np.float32)
        one_hot[state] = 1.0
        return torch.tensor(one_hot, device=self.device)

    def get_action(self, state: int, training: bool = True) -> Tuple[int, float, float]:
        """
        Get action from current policy.

        Args:
            state: Current state
            training: Whether in training mode

        Returns:
            action: Selected action
            log_prob: Log probability of action
            value: State value estimate
        """
        state_tensor = self._state_to_tensor(state).unsqueeze(0)

        with torch.no_grad():
            action_probs, value = self.network(state_tensor)

        if training:
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob.item(), value.item()
        else:
            return torch.argmax(action_probs).item(), 0, value.item()

    def compute_gae(self, rewards: List[float], values: List[float],
                    dones: List[bool], last_value: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation.

        GAE formula:
            A_t = sum_{l=0}^{T-t-1} (gamma * lambda)^l * delta_{t+l}
            delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)

        Args:
            rewards: List of rewards
            values: List of value estimates
            dones: List of done flags
            last_value: Value estimate of final state

        Returns:
            advantages: GAE advantages
            returns: Target returns (advantages + values)
        """
        n_steps = len(rewards)
        advantages = np.zeros(n_steps, dtype=np.float32)
        returns = np.zeros(n_steps, dtype=np.float32)

        last_gae = 0
        next_value = last_value

        # Compute GAE backwards
        for t in reversed(range(n_steps)):
            if dones[t]:
                next_value = 0
                last_gae = 0

            delta = rewards[t] + self.gamma * next_value - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + values[t]
            next_value = values[t]

        return advantages, returns

    def update(self) -> Dict:
        """
        Update policy using PPO.

        Returns:
            Dictionary of training metrics
        """
        # Get last value for GAE computation
        if len(self.buffer) == 0:
            return {}

        last_state = self.buffer.states[-1]
        with torch.no_grad():
            last_state_tensor = self._state_to_tensor(last_state).unsqueeze(0)
            _, last_value = self.network(last_state_tensor)
            last_value = last_value.item()

        # Compute GAE
        advantages, returns = self.compute_gae(
            self.buffer.rewards,
            self.buffer.values,
            self.buffer.dones,
            last_value if not self.buffer.dones[-1] else 0
        )

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert to tensors
        states = torch.stack([self._state_to_tensor(s) for s in self.buffer.states])
        actions = torch.tensor(self.buffer.actions, dtype=torch.long, device=self.device)
        old_log_probs = torch.tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=self.device)

        # Track metrics
        epoch_policy_losses = []
        epoch_value_losses = []
        epoch_entropy = []
        epoch_clip_fractions = []
        epoch_approx_kl = []

        # PPO update for n_epochs
        n_samples = len(self.buffer)

        for epoch in range(self.n_epochs):
            # Create random mini-batches
            indices = np.arange(n_samples)
            np.random.shuffle(indices)

            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]

                # Get batch data
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]

                # Forward pass
                action_probs, values = self.network(batch_states)
                values = values.squeeze()

                # Get new log probabilities
                dist = torch.distributions.Categorical(action_probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # Compute probability ratio
                ratio = torch.exp(new_log_probs - batch_old_log_probs)

                # Clipped surrogate objective
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(values, batch_returns)

                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                # Update network
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Track metrics
                with torch.no_grad():
                    clip_fraction = ((ratio - 1).abs() > self.clip_epsilon).float().mean().item()
                    approx_kl = (batch_old_log_probs - new_log_probs).mean().item()

                epoch_policy_losses.append(policy_loss.item())
                epoch_value_losses.append(value_loss.item())
                epoch_entropy.append(entropy.item())
                epoch_clip_fractions.append(clip_fraction)
                epoch_approx_kl.append(approx_kl)

        # Store average metrics
        self.policy_losses.append(np.mean(epoch_policy_losses))
        self.value_losses.append(np.mean(epoch_value_losses))
        self.entropy_history.append(np.mean(epoch_entropy))
        self.clip_fractions.append(np.mean(epoch_clip_fractions))
        self.approx_kl_history.append(np.mean(epoch_approx_kl))

        # Clear buffer
        self.buffer.clear()

        return {
            'policy_loss': self.policy_losses[-1],
            'value_loss': self.value_losses[-1],
            'entropy': self.entropy_history[-1],
            'clip_fraction': self.clip_fractions[-1],
            'approx_kl': self.approx_kl_history[-1]
        }

    def train(self, env, n_episodes: int = 1000, max_steps: int = 200,
              rollout_length: int = 128, verbose: bool = True,
              log_interval: int = 100) -> Dict:
        """
        Train the PPO agent.

        Args:
            env: Environment to train on
            n_episodes: Number of training episodes
            max_steps: Maximum steps per episode
            rollout_length: Number of steps before policy update
            verbose: Whether to print progress
            log_interval: How often to log

        Returns:
            Training statistics
        """
        if verbose:
            print("=" * 60)
            print("Starting PPO + GAE Training (BONUS EXTENSION)")
            print(f"Episodes: {n_episodes}, Max steps: {max_steps}")
            print(f"LR: {self.lr}, Gamma: {self.gamma}, GAE Lambda: {self.gae_lambda}")
            print(f"Clip Epsilon: {self.clip_epsilon}, Epochs: {self.n_epochs}")
            print(f"Device: {self.device}")
            print("=" * 60)

        start_time = time.time()
        total_steps = 0

        for episode in range(n_episodes):
            state, _ = env.reset(seed=episode)
            episode_reward = 0

            for step in range(max_steps):
                # Get action from policy
                action, log_prob, value = self.get_action(state, training=True)

                # Take action
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                # Store transition
                self.buffer.add(state, action, reward, done, log_prob, value)

                episode_reward += reward
                total_steps += 1
                state = next_state

                # Update policy every rollout_length steps
                if len(self.buffer) >= rollout_length or done:
                    self.update()

                if done:
                    break

            # Record episode metrics
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(step + 1)

            # Log progress
            if verbose and (episode + 1) % log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-log_interval:])
                avg_length = np.mean(self.episode_lengths[-log_interval:])
                avg_entropy = np.mean(self.entropy_history[-log_interval:]) if self.entropy_history else 0
                avg_clip = np.mean(self.clip_fractions[-log_interval:]) if self.clip_fractions else 0
                print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}, "
                      f"Avg Length = {avg_length:.1f}, Entropy = {avg_entropy:.4f}, "
                      f"Clip Frac = {avg_clip:.3f}")

        total_time = time.time() - start_time

        stats = {
            'algorithm': 'PPO+GAE',
            'n_episodes': n_episodes,
            'total_time': total_time,
            'total_steps': total_steps,
            'mean_reward_last_100': np.mean(self.episode_rewards[-100:]),
            'std_reward_last_100': np.std(self.episode_rewards[-100:]),
            'mean_length_last_100': np.mean(self.episode_lengths[-100:]),
            'lr': self.lr,
            'gamma': self.gamma,
            'gae_lambda': self.gae_lambda,
            'clip_epsilon': self.clip_epsilon
        }

        if verbose:
            print("\n" + "=" * 60)
            print("Training Complete!")
            print(f"Total time: {total_time:.2f}s")
            print(f"Mean reward (last 100): {stats['mean_reward_last_100']:.2f}")
            print("=" * 60)

        return stats

    def get_policy(self) -> np.ndarray:
        """Get greedy policy."""
        policy = np.zeros(self.n_states, dtype=np.int32)
        self.network.eval()

        with torch.no_grad():
            for s in range(self.n_states):
                state_tensor = self._state_to_tensor(s).unsqueeze(0)
                action_probs = self.network.get_action_probs(state_tensor)
                policy[s] = torch.argmax(action_probs).item()

        return policy

    def get_value_function(self) -> np.ndarray:
        """Get value function."""
        values = np.zeros(self.n_states)
        self.network.eval()

        with torch.no_grad():
            for s in range(self.n_states):
                state_tensor = self._state_to_tensor(s).unsqueeze(0)
                values[s] = self.network.get_value(state_tensor).item()

        return values

    def get_policy_probs(self) -> np.ndarray:
        """Get action probabilities for all states."""
        policy_probs = np.zeros((self.n_states, self.n_actions))
        self.network.eval()

        with torch.no_grad():
            for s in range(self.n_states):
                state_tensor = self._state_to_tensor(s).unsqueeze(0)
                probs = self.network.get_action_probs(state_tensor).cpu().numpy()[0]
                policy_probs[s] = probs

        return policy_probs

    def evaluate_policy(self, env, n_episodes: int = 100, max_steps: int = 200,
                       seed: int = 42) -> Dict:
        """Evaluate the learned policy."""
        episode_rewards = []
        episode_lengths = []
        successes = 0

        self.network.eval()

        for ep in range(n_episodes):
            state, _ = env.reset(seed=seed + ep)
            total_reward = 0

            for step in range(max_steps):
                action, _, _ = self.get_action(state, training=False)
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
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'n_states': self.n_states,
            'n_actions': self.n_actions,
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses,
            'entropy_history': self.entropy_history,
        }, filepath)

    def load(self, filepath: str):
        """Load agent from file."""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.episode_rewards = checkpoint['episode_rewards']
        self.episode_lengths = checkpoint['episode_lengths']


def run_ablation_study(env, n_episodes: int = 500, seed: int = 42) -> Dict:
    """
    Run ablation study comparing different PPO configurations.

    Compares:
    1. PPO with GAE (lambda=0.95)
    2. PPO without GAE (lambda=1.0, effectively MC)
    3. PPO with different clip epsilons

    Returns:
        Dictionary with results for each configuration
    """
    results = {}

    configs = [
        {'name': 'PPO+GAE (λ=0.95)', 'gae_lambda': 0.95, 'clip_epsilon': 0.2},
        {'name': 'PPO+MC (λ=1.0)', 'gae_lambda': 1.0, 'clip_epsilon': 0.2},
        {'name': 'PPO+TD (λ=0.0)', 'gae_lambda': 0.0, 'clip_epsilon': 0.2},
        {'name': 'PPO (ε=0.1)', 'gae_lambda': 0.95, 'clip_epsilon': 0.1},
        {'name': 'PPO (ε=0.3)', 'gae_lambda': 0.95, 'clip_epsilon': 0.3},
    ]

    for config in configs:
        print(f"\n{'='*60}")
        print(f"Running: {config['name']}")
        print('='*60)

        agent = PPOAgent(
            n_states=env.get_state_space(),
            n_actions=env.get_action_space(),
            gae_lambda=config['gae_lambda'],
            clip_epsilon=config['clip_epsilon'],
            seed=seed
        )

        stats = agent.train(env, n_episodes=n_episodes, verbose=False)
        eval_stats = agent.evaluate_policy(env, n_episodes=100)

        results[config['name']] = {
            'episode_rewards': agent.episode_rewards,
            'eval_mean_reward': eval_stats['mean_reward'],
            'eval_success_rate': eval_stats['success_rate'],
            'training_time': stats['total_time']
        }

        print(f"Eval: Mean reward = {eval_stats['mean_reward']:.2f}, "
              f"Success rate = {eval_stats['success_rate']:.2%}")

    return results


if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from env.gridworld import create_default_gridworld

    print("Testing PPO + GAE Agent (Bonus Extension)...")

    env = create_default_gridworld('medium')

    agent = PPOAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        n_epochs=10,
        seed=42
    )

    stats = agent.train(env, n_episodes=1000, verbose=True)

    eval_stats = agent.evaluate_policy(env, n_episodes=100)
    print(f"\nEvaluation: Mean reward = {eval_stats['mean_reward']:.2f}, "
          f"Success rate = {eval_stats['success_rate']:.2%}")

    # Run ablation study
    print("\n" + "="*60)
    print("ABLATION STUDY")
    print("="*60)
    ablation_results = run_ablation_study(env, n_episodes=500)

    print("\nPPO + GAE test complete!")
