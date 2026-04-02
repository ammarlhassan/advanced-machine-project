from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim


class ActorCriticNetwork(nn.Module):
    def __init__(self, input_size: int, n_actions: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, n_actions)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(inputs)
        return F.softmax(self.actor(features), dim=-1), self.critic(features)


class RolloutBuffer:
    def __init__(self) -> None:
        self.observations: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.log_probs: list[float] = []
        self.values: list[float] = []

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
    ) -> None:
        self.observations.append(np.asarray(observation, dtype=np.float32).copy())
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self) -> None:
        self.observations.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()

    def __len__(self) -> int:
        return len(self.observations)


class PPOAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        observation_size: int | None = None,
        observation_mode: str = "reward_aware",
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
        device: str | None = None,
    ) -> None:
        self.n_states = n_states
        self.observation_size = observation_size or n_states
        self.observation_mode = observation_mode
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.hidden_size = hidden_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.seed_value = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)

        self.network = ActorCriticNetwork(self.observation_size, n_actions, hidden_size).to(
            self.device
        )
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.buffer = RolloutBuffer()

        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.policy_losses: list[float] = []
        self.value_losses: list[float] = []
        self.entropy_history: list[float] = []
        self.clip_fractions: list[float] = []
        self.approx_kl_history: list[float] = []
        self.state_visits = np.zeros(n_states, dtype=np.float64)

    def _default_observation(self, state: int) -> np.ndarray:
        observation = np.zeros(self.observation_size, dtype=np.float32)
        observation[state] = 1.0
        if self.observation_mode == "reward_aware" and self.observation_size > self.n_states:
            observation[self.n_states :] = 1.0
        return observation

    def _observation_tensor(self, observation: int | np.ndarray | list[float]) -> torch.Tensor:
        if isinstance(observation, int):
            batch = self._default_observation(observation).reshape(1, -1)
        else:
            batch = np.asarray(observation, dtype=np.float32)
            if batch.ndim == 1:
                if batch.size == self.observation_size:
                    batch = batch.reshape(1, -1)
                else:
                    batch = np.vstack(
                        [self._default_observation(int(state)) for state in batch.astype(np.int64)]
                    )
        return torch.tensor(batch, device=self.device)

    def get_action(
        self,
        observation: int | np.ndarray | list[float],
        *,
        training: bool = True,
    ) -> tuple[int, float, float]:
        observation_tensor = self._observation_tensor(observation)
        with torch.no_grad():
            action_probs, value = self.network(observation_tensor)
        if training:
            distribution = torch.distributions.Categorical(action_probs)
            action = distribution.sample()
            return (
                int(action.item()),
                float(distribution.log_prob(action).item()),
                float(value.item()),
            )
        return int(torch.argmax(action_probs).item()), 0.0, float(value.item())

    def _compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        dones: list[bool],
        last_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros(len(rewards), dtype=np.float32)
        returns = np.zeros(len(rewards), dtype=np.float32)
        next_value = last_value
        gae = 0.0
        for index in reversed(range(len(rewards))):
            if dones[index]:
                next_value = 0.0
                gae = 0.0
            delta = rewards[index] + self.gamma * next_value - values[index]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[index] = gae
            returns[index] = gae + values[index]
            next_value = values[index]
        return advantages, returns

    def update(
        self,
        bootstrap_observation: np.ndarray | None,
        bootstrap_done: bool,
    ) -> dict[str, float]:
        if not self.buffer:
            return {}
        last_value = 0.0
        if bootstrap_observation is not None and not bootstrap_done:
            with torch.no_grad():
                _, value = self.network(self._observation_tensor(bootstrap_observation))
            last_value = float(value.item())
        advantages, returns = self._compute_gae(
            self.buffer.rewards,
            self.buffer.values,
            self.buffer.dones,
            last_value,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        observations = self._observation_tensor(np.stack(self.buffer.observations))
        actions = torch.tensor(self.buffer.actions, dtype=torch.long, device=self.device)
        old_log_probs = torch.tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=self.device)

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        clip_fractions: list[float] = []
        approx_kls: list[float] = []

        indices = np.arange(len(self.buffer))
        for _ in range(self.n_epochs):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch_indices = indices[start : start + self.batch_size]
                batch_observations = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]

                action_probs, values = self.network(batch_observations)
                values = values.squeeze(-1)
                distribution = torch.distributions.Categorical(action_probs)
                new_log_probs = distribution.log_prob(batch_actions)
                entropy = distribution.entropy().mean()

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surrogate_one = ratio * batch_advantages
                surrogate_two = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * batch_advantages
                policy_loss = -torch.min(surrogate_one, surrogate_two).mean()
                value_loss = F.mse_loss(values, batch_returns)
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    clip_fraction = float(
                        ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()
                    )
                    approx_kl = float((batch_old_log_probs - new_log_probs).mean().item())

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                clip_fractions.append(clip_fraction)
                approx_kls.append(approx_kl)

        self.policy_losses.append(float(np.mean(policy_losses)))
        self.value_losses.append(float(np.mean(value_losses)))
        self.entropy_history.append(float(np.mean(entropies)))
        self.clip_fractions.append(float(np.mean(clip_fractions)))
        self.approx_kl_history.append(float(np.mean(approx_kls)))
        self.buffer.clear()
        return {
            "policy_loss": self.policy_losses[-1],
            "value_loss": self.value_losses[-1],
            "entropy": self.entropy_history[-1],
            "clip_fraction": self.clip_fractions[-1],
            "approx_kl": self.approx_kl_history[-1],
        }

    def train(
        self,
        env: Any,
        *,
        n_episodes: int = 1000,
        max_steps: int | None = None,
        rollout_length: int = 128,
        verbose: bool = False,
        log_interval: int = 100,
    ) -> dict[str, Any]:
        max_steps = max_steps or env.max_steps
        start_time = time.time()
        total_steps = 0
        for episode in range(n_episodes):
            state, _ = env.reset(seed=self.seed_value + episode)
            observation = env.observe(mode=self.observation_mode)
            episode_reward = 0.0
            steps_taken = 0
            for step_idx in range(max_steps):
                self.state_visits[state] += 1
                action, log_prob, value = self.get_action(observation, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_observation = env.observe(mode=self.observation_mode)
                done = terminated or truncated
                self.buffer.add(observation, action, reward, done, log_prob, value)
                total_steps += 1
                episode_reward += reward
                state = next_state
                observation = next_observation
                steps_taken = step_idx + 1
                if len(self.buffer) >= rollout_length or done:
                    self.update(next_observation, done)
                if done:
                    break
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(steps_taken)
            if verbose and (episode + 1) % log_interval == 0:
                recent = self.episode_rewards[-log_interval:]
                print({"episode": episode + 1, "mean_reward": float(np.mean(recent))})
        total_time = time.time() - start_time
        return {
            "algorithm": "ppo",
            "n_episodes": n_episodes,
            "total_time": total_time,
            "total_steps": total_steps,
            "mean_reward_last_100": float(np.mean(self.episode_rewards[-100:])),
            "std_reward_last_100": float(np.std(self.episode_rewards[-100:])),
            "mean_length_last_100": float(np.mean(self.episode_lengths[-100:])),
            "lr": self.lr,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_epsilon": self.clip_epsilon,
        }

    def evaluate_policy(
        self,
        env: Any,
        *,
        n_episodes: int = 100,
        max_steps: int | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        max_steps = max_steps or env.max_steps
        episode_rewards: list[float] = []
        episode_lengths: list[int] = []
        successes = 0
        self.network.eval()
        for episode in range(n_episodes):
            _state, _ = env.reset(seed=seed + episode)
            observation = env.observe(mode=self.observation_mode)
            total_reward = 0.0
            steps_taken = 0
            for step_idx in range(max_steps):
                action, _, _ = self.get_action(observation, training=False)
                _next_state, reward, terminated, truncated, _ = env.step(action)
                observation = env.observe(mode=self.observation_mode)
                total_reward += reward
                steps_taken = step_idx + 1
                if terminated:
                    if reward > 0:
                        successes += 1
                    break
                if truncated:
                    break
            episode_rewards.append(total_reward)
            episode_lengths.append(steps_taken)
        return {
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "mean_length": float(np.mean(episode_lengths)),
            "success_rate": successes / n_episodes,
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
        }

    def get_policy_probs(self) -> np.ndarray:
        with torch.no_grad():
            probabilities, _ = self.network(self._observation_tensor(np.arange(self.n_states)))
        return probabilities.cpu().numpy()

    def get_policy(self) -> np.ndarray:
        return np.argmax(self.get_policy_probs(), axis=1)

    def get_value_function(self) -> np.ndarray:
        with torch.no_grad():
            _, values = self.network(self._observation_tensor(np.arange(self.n_states)))
        return values.cpu().numpy().reshape(-1)

    def save(self, path: str | Path) -> None:
        payload = {
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "n_states": self.n_states,
            "observation_size": self.observation_size,
            "observation_mode": self.observation_mode,
            "n_actions": self.n_actions,
            "lr": self.lr,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_epsilon": self.clip_epsilon,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "hidden_size": self.hidden_size,
            "entropy_coef": self.entropy_coef,
            "value_coef": self.value_coef,
            "max_grad_norm": self.max_grad_norm,
            "seed": self.seed_value,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
            "entropy_history": self.entropy_history,
            "clip_fractions": self.clip_fractions,
            "approx_kl_history": self.approx_kl_history,
            "state_visits": self.state_visits.tolist(),
        }
        torch.save(payload, Path(path))

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.network.load_state_dict(payload["network_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.observation_size = int(payload.get("observation_size", self.n_states))
        self.observation_mode = payload.get("observation_mode", self.observation_mode)
        self.episode_rewards = list(payload.get("episode_rewards", []))
        self.episode_lengths = list(payload.get("episode_lengths", []))
        self.policy_losses = list(payload.get("policy_losses", []))
        self.value_losses = list(payload.get("value_losses", []))
        self.entropy_history = list(payload.get("entropy_history", []))
        self.clip_fractions = list(payload.get("clip_fractions", []))
        self.approx_kl_history = list(payload.get("approx_kl_history", []))
        self.state_visits = np.array(payload.get("state_visits", np.zeros(self.n_states)))
