from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim


class QNetwork(nn.Module):
    def __init__(
        self,
        input_size: int,
        n_actions: int,
        hidden_size: int = 128,
        *,
        dueling: bool = True,
    ) -> None:
        super().__init__()
        self.dueling = dueling
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        if dueling:
            self.value_head = nn.Linear(hidden_size, 1)
            self.advantage_head = nn.Linear(hidden_size, n_actions)
        else:
            self.q_head = nn.Linear(hidden_size, n_actions)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(inputs)
        if not self.dueling:
            return self.q_head(features)
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int, *, prioritized: bool = False) -> None:
        self.capacity = capacity
        self.prioritized = prioritized
        self.buffer: deque[tuple[np.ndarray, int, float, np.ndarray, bool, float]] = deque(
            maxlen=capacity
        )
        self.priorities: deque[float] = deque(maxlen=capacity)
        self.max_priority = 1.0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
        discount: float,
    ) -> None:
        self.buffer.append(
            (
                np.asarray(observation, dtype=np.float32).copy(),
                int(action),
                float(reward),
                np.asarray(next_observation, dtype=np.float32).copy(),
                bool(done),
                float(discount),
            )
        )
        self.priorities.append(self.max_priority)

    def sample(
        self,
        batch_size: int,
        *,
        alpha: float = 0.6,
        beta: float = 0.4,
    ) -> tuple[
        list[tuple[np.ndarray, int, float, np.ndarray, bool, float]],
        np.ndarray,
        np.ndarray,
    ]:
        if not self.prioritized:
            indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
            weights = np.ones(batch_size, dtype=np.float32)
        else:
            priorities = np.asarray(self.priorities, dtype=np.float64)
            scaled = priorities**alpha
            probabilities = scaled / scaled.sum()
            indices = self.rng.choice(
                len(self.buffer),
                size=batch_size,
                replace=False,
                p=probabilities,
            )
            weights = (len(self.buffer) * probabilities[indices]) ** (-beta)
            weights = (weights / weights.max()).astype(np.float32)
        transitions = [self.buffer[int(index)] for index in indices]
        return transitions, indices.astype(np.int64), weights

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray, eps: float) -> None:
        if not self.prioritized:
            return
        for index, priority in zip(indices, priorities, strict=True):
            adjusted = float(abs(priority)) + eps
            self.priorities[int(index)] = adjusted
            self.max_priority = max(self.max_priority, adjusted)

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        observation_size: int | None = None,
        observation_mode: str = "reward_aware",
        lr: float = 1e-3,
        gamma: float = 0.99,
        hidden_size: int = 128,
        batch_size: int = 64,
        replay_capacity: int = 10000,
        min_replay_size: int = 256,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        target_update_interval: int = 100,
        train_frequency: int = 1,
        double_dqn: bool = True,
        dueling: bool = True,
        prioritized_replay: bool = False,
        priority_alpha: float = 0.6,
        priority_beta_start: float = 0.4,
        priority_beta_end: float = 1.0,
        priority_eps: float = 1e-5,
        n_step: int = 1,
        max_grad_norm: float = 1.0,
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
        self.batch_size = batch_size
        self.replay_capacity = replay_capacity
        self.min_replay_size = min_replay_size
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update_interval = target_update_interval
        self.train_frequency = train_frequency
        self.double_dqn = double_dqn
        self.dueling = dueling
        self.prioritized_replay = prioritized_replay
        self.priority_alpha = priority_alpha
        self.priority_beta_start = priority_beta_start
        self.priority_beta_end = priority_beta_end
        self.priority_eps = priority_eps
        self.priority_beta = priority_beta_start
        self.n_step = max(1, n_step)
        self.max_grad_norm = max_grad_norm
        self.seed_value = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)

        self.online_network = QNetwork(
            self.observation_size,
            n_actions,
            hidden_size,
            dueling=dueling,
        ).to(self.device)
        self.target_network = QNetwork(
            self.observation_size,
            n_actions,
            hidden_size,
            dueling=dueling,
        ).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(
            replay_capacity,
            seed,
            prioritized=prioritized_replay,
        )
        self.n_step_queue: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque()

        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.loss_history: list[float] = []
        self.epsilon_history: list[float] = []
        self.state_visits = np.zeros(n_states, dtype=np.float64)
        self.mean_q_history: list[float] = []
        self.training_steps = 0

    def _default_observation(self, state: int) -> np.ndarray:
        observation = np.zeros(self.observation_size, dtype=np.float32)
        observation[state] = 1.0
        if self.observation_mode == "reward_aware" and self.observation_size > self.n_states:
            observation[self.n_states :] = 1.0
        return observation

    def _observation_batch(
        self,
        observation: int | np.ndarray | list[int] | list[np.ndarray],
    ) -> np.ndarray:
        if isinstance(observation, int):
            return self._default_observation(observation).reshape(1, -1)

        batch = np.asarray(observation)
        if batch.ndim == 0:
            return self._default_observation(int(batch.item())).reshape(1, -1)
        if batch.ndim == 1:
            if batch.size == self.observation_size and not np.issubdtype(batch.dtype, np.integer):
                return batch.astype(np.float32, copy=False).reshape(1, -1)
            if batch.size == self.observation_size and self.observation_size == self.n_states:
                return batch.astype(np.float32, copy=False).reshape(1, -1)
            states = batch.astype(np.int64, copy=False).reshape(-1)
            return np.vstack([self._default_observation(int(state)) for state in states])
        return batch.astype(np.float32, copy=False)

    def _observation_tensor(
        self,
        observation: int | np.ndarray | list[int] | list[np.ndarray],
    ) -> torch.Tensor:
        return torch.tensor(self._observation_batch(observation), device=self.device)

    def _update_beta(self, progress: float) -> None:
        self.priority_beta = self.priority_beta_start + progress * (
            self.priority_beta_end - self.priority_beta_start
        )

    def get_action(
        self,
        observation: int | np.ndarray | list[float],
        *,
        training: bool = True,
    ) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            q_values = self.online_network(self._observation_tensor(observation))
        return int(torch.argmax(q_values, dim=-1).item())

    def _enqueue_transition(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        self.n_step_queue.append(
            (
                np.asarray(observation, dtype=np.float32).copy(),
                int(action),
                float(reward),
                np.asarray(next_observation, dtype=np.float32).copy(),
                bool(done),
            )
        )
        if len(self.n_step_queue) < self.n_step and not done:
            return

        while self.n_step_queue:
            cumulative_reward = 0.0
            effective_steps = 0
            terminal = False
            last_next_observation = self.n_step_queue[-1][3]
            for step_idx, (_, _, step_reward, step_next_obs, step_done) in enumerate(
                self.n_step_queue
            ):
                cumulative_reward += (self.gamma**step_idx) * step_reward
                effective_steps = step_idx + 1
                last_next_observation = step_next_obs
                terminal = step_done
                if step_done or effective_steps >= self.n_step:
                    break

            bootstrap_discount = 0.0 if terminal else self.gamma**effective_steps
            first_observation, first_action = self.n_step_queue[0][:2]
            self.replay_buffer.add(
                first_observation,
                first_action,
                cumulative_reward,
                last_next_observation,
                terminal,
                bootstrap_discount,
            )
            self.n_step_queue.popleft()

            if not done and len(self.n_step_queue) < self.n_step:
                break
        if done:
            self.n_step_queue.clear()

    def _update_network(self) -> float | None:
        if len(self.replay_buffer) < max(self.min_replay_size, self.batch_size):
            return None

        batch, indices, weights = self.replay_buffer.sample(
            self.batch_size,
            alpha=self.priority_alpha,
            beta=self.priority_beta,
        )
        observations, actions, rewards, next_observations, dones, discounts = zip(
            *batch,
            strict=True,
        )

        observation_tensor = self._observation_tensor(np.stack(observations))
        next_observation_tensor = self._observation_tensor(np.stack(next_observations))
        action_tensor = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(-1)
        reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        discount_tensor = torch.tensor(discounts, dtype=torch.float32, device=self.device)
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)

        q_values = self.online_network(observation_tensor).gather(1, action_tensor).squeeze(-1)
        with torch.no_grad():
            if self.double_dqn:
                next_actions = torch.argmax(
                    self.online_network(next_observation_tensor),
                    dim=-1,
                    keepdim=True,
                )
                next_q_values = self.target_network(next_observation_tensor).gather(
                    1,
                    next_actions,
                ).squeeze(-1)
            else:
                next_q_values = self.target_network(next_observation_tensor).max(dim=-1).values
            targets = reward_tensor + discount_tensor * next_q_values

        td_errors = targets - q_values
        elementwise_loss = F.smooth_l1_loss(q_values, targets, reduction="none")
        loss = (weight_tensor * elementwise_loss).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.replay_buffer.update_priorities(
            indices,
            td_errors.detach().abs().cpu().numpy(),
            self.priority_eps,
        )
        return float(loss.item())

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
            progress = episode / max(1, n_episodes - 1)
            self._update_beta(progress)
            state, _ = env.reset(seed=self.seed_value + episode)
            observation = env.observe(mode=self.observation_mode)
            total_reward = 0.0
            steps_taken = 0
            self.n_step_queue.clear()

            for step_idx in range(max_steps):
                self.state_visits[state] += 1
                action = self.get_action(observation, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_observation = env.observe(mode=self.observation_mode)
                done = terminated or truncated
                self._enqueue_transition(observation, action, reward, next_observation, done)

                total_reward += reward
                state = next_state
                observation = next_observation
                steps_taken = step_idx + 1
                self.training_steps += 1

                if self.training_steps % self.train_frequency == 0:
                    loss_value = self._update_network()
                    if loss_value is not None:
                        self.loss_history.append(loss_value)
                if self.training_steps % self.target_update_interval == 0:
                    self.target_network.load_state_dict(self.online_network.state_dict())
                if done:
                    break

            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(steps_taken)
            self.epsilon_history.append(self.epsilon)
            with torch.no_grad():
                state_q_values = self.online_network(
                    self._observation_tensor(np.arange(self.n_states))
                )
            self.mean_q_history.append(float(state_q_values.mean().item()))
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            if verbose and (episode + 1) % log_interval == 0:
                recent_rewards = self.episode_rewards[-log_interval:]
                print(
                    {
                        "episode": episode + 1,
                        "mean_reward": float(np.mean(recent_rewards)),
                        "epsilon": self.epsilon,
                    }
                )

        total_time = time.time() - start_time
        return {
            "algorithm": "dqn",
            "n_episodes": n_episodes,
            "total_time": total_time,
            "total_steps": self.training_steps,
            "mean_reward_last_100": float(np.mean(self.episode_rewards[-100:])),
            "std_reward_last_100": float(np.std(self.episode_rewards[-100:])),
            "mean_length_last_100": float(np.mean(self.episode_lengths[-100:])),
            "epsilon_final": self.epsilon,
            "loss_mean_last_100": (
                float(np.mean(self.loss_history[-100:])) if self.loss_history else 0.0
            ),
            "double_dqn": self.double_dqn,
            "dueling": self.dueling,
            "prioritized_replay": self.prioritized_replay,
            "n_step": self.n_step,
            "observation_mode": self.observation_mode,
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
        self.online_network.eval()

        for episode in range(n_episodes):
            _state, _ = env.reset(seed=seed + episode)
            observation = env.observe(mode=self.observation_mode)
            total_reward = 0.0
            steps_taken = 0

            for step_idx in range(max_steps):
                action = self.get_action(observation, training=False)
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

    def get_q_values(self) -> np.ndarray:
        with torch.no_grad():
            q_values = self.online_network(self._observation_tensor(np.arange(self.n_states)))
        return q_values.cpu().numpy()

    def get_policy(self) -> np.ndarray:
        return np.argmax(self.get_q_values(), axis=1)

    def get_value_function(self) -> np.ndarray:
        return np.max(self.get_q_values(), axis=1)

    def save(self, path: str | Path) -> None:
        payload = {
            "online_network_state_dict": self.online_network.state_dict(),
            "target_network_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "n_states": self.n_states,
            "observation_size": self.observation_size,
            "observation_mode": self.observation_mode,
            "n_actions": self.n_actions,
            "lr": self.lr,
            "gamma": self.gamma,
            "hidden_size": self.hidden_size,
            "batch_size": self.batch_size,
            "replay_capacity": self.replay_capacity,
            "min_replay_size": self.min_replay_size,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "target_update_interval": self.target_update_interval,
            "train_frequency": self.train_frequency,
            "double_dqn": self.double_dqn,
            "dueling": self.dueling,
            "prioritized_replay": self.prioritized_replay,
            "priority_alpha": self.priority_alpha,
            "priority_beta_start": self.priority_beta_start,
            "priority_beta_end": self.priority_beta_end,
            "priority_beta": self.priority_beta,
            "priority_eps": self.priority_eps,
            "n_step": self.n_step,
            "max_grad_norm": self.max_grad_norm,
            "seed": self.seed_value,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "loss_history": self.loss_history,
            "epsilon_history": self.epsilon_history,
            "state_visits": self.state_visits.tolist(),
            "mean_q_history": self.mean_q_history,
            "training_steps": self.training_steps,
            "replay_buffer": list(self.replay_buffer.buffer),
            "replay_priorities": list(self.replay_buffer.priorities),
        }
        torch.save(payload, Path(path))

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.online_network.load_state_dict(payload["online_network_state_dict"])
        self.target_network.load_state_dict(payload["target_network_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.observation_size = int(payload.get("observation_size", self.n_states))
        self.observation_mode = payload.get("observation_mode", self.observation_mode)
        self.priority_beta = float(payload.get("priority_beta", self.priority_beta_start))
        self.epsilon = float(payload["epsilon"])
        self.episode_rewards = list(payload.get("episode_rewards", []))
        self.episode_lengths = list(payload.get("episode_lengths", []))
        self.loss_history = list(payload.get("loss_history", []))
        self.epsilon_history = list(payload.get("epsilon_history", []))
        self.state_visits = np.array(payload.get("state_visits", np.zeros(self.n_states)))
        self.mean_q_history = list(payload.get("mean_q_history", []))
        self.training_steps = int(payload.get("training_steps", 0))
        replay_content = payload.get("replay_buffer", [])
        replay_priorities = payload.get("replay_priorities", [])
        self.replay_buffer.buffer = deque(replay_content, maxlen=self.replay_capacity)
        self.replay_buffer.priorities = deque(replay_priorities, maxlen=self.replay_capacity)
        if replay_priorities:
            self.replay_buffer.max_priority = float(max(replay_priorities))
