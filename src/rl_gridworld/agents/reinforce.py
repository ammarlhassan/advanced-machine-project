from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim


class PolicyNetwork(nn.Module):
    def __init__(self, input_size: int, n_actions: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.layers(inputs), dim=-1)


class ValueNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class REINFORCEAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        observation_size: int | None = None,
        observation_mode: str = "reward_aware",
        lr: float = 1e-3,
        gamma: float = 0.99,
        hidden_size: int = 64,
        use_baseline: bool = True,
        baseline_lr: float = 1e-3,
        entropy_coef: float = 0.01,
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
        self.use_baseline = use_baseline
        self.baseline_lr = baseline_lr
        self.entropy_coef = entropy_coef
        self.seed_value = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.policy = PolicyNetwork(self.observation_size, n_actions, hidden_size).to(self.device)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.baseline = (
            ValueNetwork(self.observation_size, hidden_size).to(self.device)
            if use_baseline
            else None
        )
        self.baseline_optimizer = (
            optim.Adam(self.baseline.parameters(), lr=baseline_lr)
            if self.baseline is not None
            else None
        )

        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.policy_losses: list[float] = []
        self.baseline_losses: list[float] = []
        self.entropy_history: list[float] = []
        self.state_visits = np.zeros(n_states, dtype=np.float64)

    def _default_observation(self, state: int) -> np.ndarray:
        observation = np.zeros(self.observation_size, dtype=np.float32)
        observation[state] = 1.0
        if self.observation_mode == "reward_aware" and self.observation_size > self.n_states:
            observation[self.n_states :] = 1.0
        return observation

    def _observation_tensor(self, observation: int | np.ndarray | list[float]) -> torch.Tensor:
        if isinstance(observation, int):
            array = self._default_observation(observation).reshape(1, -1)
        else:
            array = np.asarray(observation, dtype=np.float32)
            if array.ndim == 1:
                if array.size == self.observation_size:
                    array = array.reshape(1, -1)
                else:
                    array = np.vstack(
                        [self._default_observation(int(state)) for state in array.astype(np.int64)]
                    )
        return torch.tensor(array, device=self.device)

    def get_action(
        self,
        observation: int | np.ndarray | list[float],
        *,
        training: bool = True,
    ) -> tuple[int, torch.Tensor | None]:
        observation_tensor = self._observation_tensor(observation)
        if training:
            action_probs = self.policy(observation_tensor)
            distribution = torch.distributions.Categorical(action_probs)
            action = distribution.sample()
            return int(action.item()), distribution.log_prob(action)
        with torch.no_grad():
            action_probs = self.policy(observation_tensor)
        return int(torch.argmax(action_probs).item()), None

    def _compute_returns(self, rewards: list[float]) -> torch.Tensor:
        returns = []
        discounted = 0.0
        for reward in reversed(rewards):
            discounted = reward + self.gamma * discounted
            returns.insert(0, discounted)
        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=self.device)
        if returns_tensor.numel() > 1:
            returns_tensor = (
                returns_tensor - returns_tensor.mean()
            ) / (returns_tensor.std() + 1e-8)
        return returns_tensor

    def update(
        self,
        observations: list[np.ndarray],
        rewards: list[float],
        log_probs: list[torch.Tensor],
    ) -> dict[str, float]:
        returns = self._compute_returns(rewards)
        advantages = returns
        baseline_loss_value = 0.0

        observation_batch = self._observation_tensor(np.stack(observations))
        if self.baseline is not None and self.baseline_optimizer is not None:
            values = self.baseline(observation_batch).squeeze(-1)
            advantages = returns - values.detach()
            baseline_loss = F.mse_loss(values, returns)
            self.baseline_optimizer.zero_grad()
            baseline_loss.backward()
            self.baseline_optimizer.step()
            baseline_loss_value = float(baseline_loss.item())
            self.baseline_losses.append(baseline_loss_value)

        log_prob_batch = torch.stack(log_probs)
        action_probs = self.policy(observation_batch)
        entropy = -(action_probs * torch.log(action_probs + 1e-8)).sum(dim=-1).mean()
        policy_loss = -(log_prob_batch * advantages).mean()
        loss = policy_loss - self.entropy_coef * entropy

        self.policy_optimizer.zero_grad()
        loss.backward()
        self.policy_optimizer.step()

        self.policy_losses.append(float(policy_loss.item()))
        self.entropy_history.append(float(entropy.item()))
        return {
            "policy_loss": float(policy_loss.item()),
            "baseline_loss": baseline_loss_value,
            "entropy": float(entropy.item()),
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
            observations: list[np.ndarray] = []
            rewards: list[float] = []
            log_probs: list[torch.Tensor] = []
            for _step in range(max_steps):
                self.state_visits[state] += 1
                action, log_prob = self.get_action(observation, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                observations.append(np.asarray(observation, dtype=np.float32).copy())
                rewards.append(reward)
                log_probs.append(log_prob)
                state = next_state
                observation = env.observe(mode=self.observation_mode)
                if terminated or truncated:
                    break
            self.episode_rewards.append(float(sum(rewards)))
            self.episode_lengths.append(len(rewards))
            if observations:
                self.update(observations, rewards, log_probs)
            if verbose and (episode + 1) % log_interval == 0:
                recent = self.episode_rewards[-log_interval:]
                print({"episode": episode + 1, "mean_reward": float(np.mean(recent))})
        total_time = time.time() - start_time
        return {
            "algorithm": "reinforce",
            "n_episodes": n_episodes,
            "total_time": total_time,
            "mean_reward_last_100": float(np.mean(self.episode_rewards[-100:])),
            "std_reward_last_100": float(np.std(self.episode_rewards[-100:])),
            "use_baseline": self.use_baseline,
            "lr": self.lr,
            "gamma": self.gamma,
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
        self.policy.eval()
        for episode in range(n_episodes):
            _state, _ = env.reset(seed=seed + episode)
            observation = env.observe(mode=self.observation_mode)
            total_reward = 0.0
            steps_taken = 0
            for step_idx in range(max_steps):
                action, _ = self.get_action(observation, training=False)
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
        self.policy.eval()
        with torch.no_grad():
            probabilities = self.policy(self._observation_tensor(np.arange(self.n_states)))
        return probabilities.cpu().numpy()

    def get_policy(self) -> np.ndarray:
        return np.argmax(self.get_policy_probs(), axis=1)

    def get_value_function(self) -> np.ndarray:
        if self.baseline is None:
            return np.zeros(self.n_states, dtype=np.float64)
        self.baseline.eval()
        with torch.no_grad():
            values = self.baseline(self._observation_tensor(np.arange(self.n_states)))
        return values.cpu().numpy().reshape(-1)

    def save(self, path: str | Path) -> None:
        payload = {
            "policy_state_dict": self.policy.state_dict(),
            "baseline_state_dict": (
                self.baseline.state_dict() if self.baseline is not None else None
            ),
            "n_states": self.n_states,
            "observation_size": self.observation_size,
            "observation_mode": self.observation_mode,
            "n_actions": self.n_actions,
            "lr": self.lr,
            "gamma": self.gamma,
            "hidden_size": self.hidden_size,
            "use_baseline": self.use_baseline,
            "baseline_lr": self.baseline_lr,
            "entropy_coef": self.entropy_coef,
            "seed": self.seed_value,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "state_visits": self.state_visits.tolist(),
        }
        torch.save(payload, Path(path))

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.policy.load_state_dict(payload["policy_state_dict"])
        if self.baseline is not None and payload.get("baseline_state_dict") is not None:
            self.baseline.load_state_dict(payload["baseline_state_dict"])
        self.observation_size = int(payload.get("observation_size", self.n_states))
        self.observation_mode = payload.get("observation_mode", self.observation_mode)
        self.episode_rewards = list(payload.get("episode_rewards", []))
        self.episode_lengths = list(payload.get("episode_lengths", []))
        self.state_visits = np.array(payload.get("state_visits", np.zeros(self.n_states)))
