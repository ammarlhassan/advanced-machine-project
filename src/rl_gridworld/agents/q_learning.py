from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int = 42,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.seed_value = seed
        self.rng = np.random.default_rng(seed)

        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.epsilon_history: list[float] = []
        self.td_errors: list[float] = []
        self.state_visits = np.zeros(n_states, dtype=np.float64)
        self.state_action_visits = np.zeros((n_states, n_actions), dtype=np.float64)

    def get_action(self, state: int, *, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        self.state_visits[state] += 1
        self.state_action_visits[state, action] += 1
        td_target = reward if done else reward + self.gamma * np.max(self.Q[next_state])
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error
        return float(td_error)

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
            total_reward = 0.0
            episode_td_errors: list[float] = []
            steps_taken = 0
            for step_idx in range(max_steps):
                action = self.get_action(state, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                td_error = self.update(state, action, reward, next_state, done)
                episode_td_errors.append(abs(td_error))
                total_reward += reward
                state = next_state
                steps_taken = step_idx + 1
                if done:
                    break
            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(steps_taken)
            self.epsilon_history.append(self.epsilon)
            self.td_errors.append(float(np.mean(episode_td_errors)) if episode_td_errors else 0.0)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            if verbose and (episode + 1) % log_interval == 0:
                recent = self.episode_rewards[-log_interval:]
                print(
                    {
                        "episode": episode + 1,
                        "mean_reward": float(np.mean(recent)),
                        "epsilon": self.epsilon,
                    }
                )
        total_time = time.time() - start_time
        return {
            "algorithm": "q_learning",
            "n_episodes": n_episodes,
            "total_time": total_time,
            "final_epsilon": self.epsilon,
            "mean_reward_last_100": float(np.mean(self.episode_rewards[-100:])),
            "std_reward_last_100": float(np.std(self.episode_rewards[-100:])),
            "mean_length_last_100": float(np.mean(self.episode_lengths[-100:])),
            "alpha": self.alpha,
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
        for episode in range(n_episodes):
            state, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            steps_taken = 0
            for step_idx in range(max_steps):
                action = self.get_action(state, training=False)
                next_state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                state = next_state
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

    def get_value_function(self) -> np.ndarray:
        return np.max(self.Q, axis=1)

    def get_policy(self) -> np.ndarray:
        return np.argmax(self.Q, axis=1)

    def save(self, path: str | Path) -> None:
        payload = {
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "seed": self.seed_value,
            "Q": self.Q.tolist(),
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "epsilon_history": self.epsilon_history,
            "td_errors": self.td_errors,
            "state_visits": self.state_visits.tolist(),
        }
        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def load(self, path: str | Path) -> None:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.Q = np.array(payload["Q"], dtype=np.float64)
        self.epsilon = float(payload["epsilon"])
        self.episode_rewards = list(payload.get("episode_rewards", []))
        self.episode_lengths = list(payload.get("episode_lengths", []))
        self.epsilon_history = list(payload.get("epsilon_history", []))
        self.td_errors = list(payload.get("td_errors", []))
        self.state_visits = np.array(
            payload.get("state_visits", np.zeros(self.n_states)),
            dtype=np.float64,
        )
