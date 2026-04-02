from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np


class ValueIterationAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        transition_model: dict[int, dict[int, list[tuple[float, int, float, bool]]]],
        *,
        gamma: float = 0.99,
        theta: float = 1e-6,
        max_iterations: int = 1000,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.transition_model = transition_model
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations

        self.V = np.zeros(n_states, dtype=np.float64)
        self.policy = np.zeros(n_states, dtype=np.int32)
        self.value_history: list[np.ndarray] = []
        self.delta_history: list[float] = []
        self.iteration_times: list[float] = []
        self.converged = False
        self.convergence_iteration: int | None = None

    def _q_value(self, state: int, action: int) -> float:
        q_value = 0.0
        for probability, next_state, reward, done in self.transition_model[state][action]:
            if done:
                q_value += probability * reward
            else:
                q_value += probability * (reward + self.gamma * self.V[next_state])
        return q_value

    def train(self, *, verbose: bool = False) -> dict[str, Any]:
        start_time = time.time()
        for iteration in range(self.max_iterations):
            step_start = time.time()
            delta = 0.0
            previous = self.V.copy()
            for state in range(self.n_states):
                q_values = [self._q_value(state, action) for action in range(self.n_actions)]
                self.V[state] = max(q_values)
                delta = max(delta, abs(self.V[state] - previous[state]))
            self.value_history.append(self.V.copy())
            self.delta_history.append(delta)
            self.iteration_times.append(time.time() - step_start)
            if delta < self.theta:
                self.converged = True
                self.convergence_iteration = iteration + 1
                break
        self._extract_policy()
        total_time = time.time() - start_time
        stats = {
            "algorithm": "value_iteration",
            "converged": self.converged,
            "iterations": len(self.delta_history),
            "final_delta": self.delta_history[-1] if self.delta_history else None,
            "total_time": total_time,
            "avg_iteration_time": (
                float(np.mean(self.iteration_times)) if self.iteration_times else 0.0
            ),
            "gamma": self.gamma,
            "theta": self.theta,
            "max_iterations": self.max_iterations,
        }
        if verbose:
            print(stats)
        return stats

    def _extract_policy(self) -> None:
        for state in range(self.n_states):
            q_values = [self._q_value(state, action) for action in range(self.n_actions)]
            self.policy[state] = int(np.argmax(q_values))

    def get_action(self, state: int) -> int:
        return int(self.policy[state])

    def get_value_function(self) -> np.ndarray:
        return self.V.copy()

    def get_policy(self) -> np.ndarray:
        return self.policy.copy()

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
                action = self.get_action(state)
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

    def save(self, path: str | Path) -> None:
        payload = {
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "gamma": self.gamma,
            "theta": self.theta,
            "max_iterations": self.max_iterations,
            "V": self.V.tolist(),
            "policy": self.policy.tolist(),
            "delta_history": self.delta_history,
            "converged": self.converged,
            "convergence_iteration": self.convergence_iteration,
        }
        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def load(self, path: str | Path) -> None:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.V = np.array(payload["V"], dtype=np.float64)
        self.policy = np.array(payload["policy"], dtype=np.int32)
        self.delta_history = list(payload.get("delta_history", []))
        self.converged = bool(payload.get("converged", False))
        self.convergence_iteration = payload.get("convergence_iteration")
