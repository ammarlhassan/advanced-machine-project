from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim


class A2CNetwork(nn.Module):
    def __init__(self, input_size: int, n_actions: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_size, n_actions)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(inputs)
        logits = self.actor(features)
        values = self.critic(features).squeeze(-1)
        return logits, values


class RolloutBatch:
    def __init__(self) -> None:
        self.observations: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.log_probs: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        log_prob: torch.Tensor,
        value: torch.Tensor,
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


class A2CAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        observation_size: int | None = None,
        observation_mode: str = "reward_aware",
        lr: float = 3e-4,
        gamma: float = 0.99,
        hidden_size: int = 64,
        rollout_length: int = 32,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        normalize_advantages: bool = True,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.n_states = n_states
        self.observation_size = observation_size or n_states
        self.observation_mode = observation_mode
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.hidden_size = hidden_size
        self.rollout_length = rollout_length
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages
        self.seed_value = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.network = A2CNetwork(self.observation_size, n_actions, hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.rollout = RolloutBatch()

        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.policy_losses: list[float] = []
        self.value_losses: list[float] = []
        self.entropy_history: list[float] = []
        self.state_visits = np.zeros(n_states, dtype=np.float64)
        self.training_steps = 0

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
    ) -> tuple[int, torch.Tensor | None, torch.Tensor | None]:
        observation_tensor = self._observation_tensor(observation)
        logits, values = self.network(observation_tensor)
        distribution = torch.distributions.Categorical(logits=logits)
        if training:
            action = distribution.sample()
            return int(action.item()), distribution.log_prob(action), values.squeeze(0)
        action = torch.argmax(logits, dim=-1)
        return int(action.item()), None, values.squeeze(0)

    def _update(self, bootstrap_value: torch.Tensor | None) -> dict[str, float]:
        if not self.rollout:
            return {}

        returns: list[torch.Tensor] = []
        running_return = (
            bootstrap_value.detach()
            if bootstrap_value is not None
            else torch.tensor(0.0, device=self.device)
        )
        rollout_rewards = reversed(self.rollout.rewards)
        rollout_dones = reversed(self.rollout.dones)
        for reward, done in zip(rollout_rewards, rollout_dones, strict=True):
            running_return = torch.tensor(reward, dtype=torch.float32, device=self.device) + (
                self.gamma * running_return * (1.0 - float(done))
            )
            returns.insert(0, running_return)

        returns_tensor = torch.stack(returns)
        value_tensor = torch.stack(self.rollout.values).view(-1)
        log_prob_tensor = torch.stack(self.rollout.log_probs)
        advantage_tensor = returns_tensor - value_tensor
        if self.normalize_advantages and advantage_tensor.numel() > 1:
            advantage_tensor = (
                advantage_tensor - advantage_tensor.mean()
            ) / (advantage_tensor.std() + 1e-8)

        observation_batch = self._observation_tensor(np.stack(self.rollout.observations))
        logits, _ = self.network(observation_batch)
        distribution = torch.distributions.Categorical(logits=logits)
        entropy = distribution.entropy().mean()

        policy_loss = -(log_prob_tensor * advantage_tensor.detach()).mean()
        value_loss = F.mse_loss(value_tensor, returns_tensor)
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.policy_losses.append(float(policy_loss.item()))
        self.value_losses.append(float(value_loss.item()))
        self.entropy_history.append(float(entropy.item()))
        self.rollout.clear()
        return {
            "policy_loss": self.policy_losses[-1],
            "value_loss": self.value_losses[-1],
            "entropy": self.entropy_history[-1],
        }

    def train(
        self,
        env: Any,
        *,
        n_episodes: int = 1000,
        max_steps: int | None = None,
        verbose: bool = False,
        log_interval: int = 100,
    ) -> dict[str, Any]:
        max_steps = max_steps or env.max_steps
        start_time = time.time()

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

                self.rollout.add(observation, action, reward, done, log_prob, value)
                self.training_steps += 1
                episode_reward += reward
                state = next_state
                observation = next_observation
                steps_taken = step_idx + 1

                bootstrap_value: torch.Tensor | None = None
                if not done:
                    with torch.no_grad():
                        _, _, bootstrap_value = self.get_action(observation, training=False)

                if len(self.rollout) >= self.rollout_length or done:
                    self._update(bootstrap_value if not done else None)

                if done:
                    break

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(steps_taken)
            if verbose and (episode + 1) % log_interval == 0:
                recent_rewards = self.episode_rewards[-log_interval:]
                print(
                    {
                        "episode": episode + 1,
                        "mean_reward": float(np.mean(recent_rewards)),
                    }
                )

        total_time = time.time() - start_time
        return {
            "algorithm": "a2c",
            "n_episodes": n_episodes,
            "total_time": total_time,
            "total_steps": self.training_steps,
            "mean_reward_last_100": float(np.mean(self.episode_rewards[-100:])),
            "std_reward_last_100": float(np.std(self.episode_rewards[-100:])),
            "mean_length_last_100": float(np.mean(self.episode_lengths[-100:])),
            "rollout_length": self.rollout_length,
            "entropy_coef": self.entropy_coef,
            "value_coef": self.value_coef,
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
            logits, _ = self.network(self._observation_tensor(np.arange(self.n_states)))
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def get_policy(self) -> np.ndarray:
        return np.argmax(self.get_policy_probs(), axis=1)

    def get_value_function(self) -> np.ndarray:
        with torch.no_grad():
            _, values = self.network(self._observation_tensor(np.arange(self.n_states)))
        return values.cpu().numpy()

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
            "hidden_size": self.hidden_size,
            "rollout_length": self.rollout_length,
            "entropy_coef": self.entropy_coef,
            "value_coef": self.value_coef,
            "max_grad_norm": self.max_grad_norm,
            "normalize_advantages": self.normalize_advantages,
            "seed": self.seed_value,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
            "entropy_history": self.entropy_history,
            "state_visits": self.state_visits.tolist(),
            "training_steps": self.training_steps,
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
        self.state_visits = np.array(payload.get("state_visits", np.zeros(self.n_states)))
        self.training_steps = int(payload.get("training_steps", 0))
