"""
Value Iteration Agent (Dynamic Programming)
AIE322 Advanced ML Final Project

Implements Value Iteration algorithm for solving MDPs with known transition dynamics.
This is a model-based approach that requires access to P(s'|s,a).

Algorithm:
    1. Initialize V(s) = 0 for all states
    2. Repeat until convergence:
       V(s) = max_a [ sum_{s'} P(s'|s,a) * (R(s,a,s') + gamma * V(s')) ]
    3. Extract policy: pi(s) = argmax_a [ sum_{s'} P(s'|s,a) * (R(s,a,s') + gamma * V(s')) ]

Complexity: O(|S|^2 * |A|) per iteration
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import time
import json


class ValueIterationAgent:
    """
    Value Iteration agent for MDPs with known dynamics.

    This agent uses Dynamic Programming to compute the optimal value function
    and extract the optimal policy. It requires access to the environment's
    transition model P(s'|s,a).
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        transition_model: Dict,
        gamma: float = 0.99,
        theta: float = 1e-6,
        max_iterations: int = 1000
    ):
        """
        Initialize Value Iteration agent.

        Args:
            n_states: Number of states in the MDP
            n_actions: Number of actions
            transition_model: P[s][a] = [(prob, next_state, reward, done), ...]
            gamma: Discount factor
            theta: Convergence threshold (max change in V)
            max_iterations: Maximum number of iterations
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.P = transition_model
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations

        # Value function and policy
        self.V = np.zeros(n_states)
        self.policy = np.zeros(n_states, dtype=np.int32)

        # Training metrics
        self.value_history = []
        self.delta_history = []
        self.iteration_times = []
        self.converged = False
        self.convergence_iteration = None

    def _compute_action_value(self, state: int, action: int) -> float:
        """
        Compute Q(s,a) = sum_{s'} P(s'|s,a) * (R + gamma * V(s'))

        Args:
            state: Current state
            action: Action to evaluate

        Returns:
            Expected value of taking action in state
        """
        q_value = 0.0

        for prob, next_state, reward, done in self.P[state][action]:
            if done:
                q_value += prob * reward
            else:
                q_value += prob * (reward + self.gamma * self.V[next_state])

        return q_value

    def train(self, verbose: bool = True) -> Dict:
        """
        Run Value Iteration until convergence.

        Args:
            verbose: Whether to print progress

        Returns:
            Training statistics dictionary
        """
        if verbose:
            print("=" * 60)
            print("Starting Value Iteration")
            print(f"States: {self.n_states}, Actions: {self.n_actions}")
            print(f"Gamma: {self.gamma}, Theta: {self.theta}")
            print("=" * 60)

        start_time = time.time()

        for iteration in range(self.max_iterations):
            iter_start = time.time()

            delta = 0.0
            V_old = self.V.copy()

            # Update value for each state
            for s in range(self.n_states):
                # Compute max Q-value over actions
                q_values = [self._compute_action_value(s, a) for a in range(self.n_actions)]

                self.V[s] = max(q_values)
                delta = max(delta, abs(self.V[s] - V_old[s]))

            # Record metrics
            iter_time = time.time() - iter_start
            self.iteration_times.append(iter_time)
            self.value_history.append(self.V.copy())
            self.delta_history.append(delta)

            if verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}: delta = {delta:.8f}, time = {iter_time:.4f}s")

            # Check convergence
            if delta < self.theta:
                self.converged = True
                self.convergence_iteration = iteration + 1
                if verbose:
                    print(f"\nConverged at iteration {iteration + 1}!")
                break

        # Extract optimal policy
        self._extract_policy()

        total_time = time.time() - start_time

        stats = {
            'algorithm': 'Value Iteration',
            'converged': self.converged,
            'iterations': len(self.delta_history),
            'final_delta': self.delta_history[-1] if self.delta_history else float('inf'),
            'total_time': total_time,
            'avg_iteration_time': np.mean(self.iteration_times),
            'gamma': self.gamma,
            'theta': self.theta
        }

        if verbose:
            print("\n" + "=" * 60)
            print("Training Complete!")
            print(f"Total iterations: {stats['iterations']}")
            print(f"Total time: {total_time:.4f}s")
            print(f"Final delta: {stats['final_delta']:.8f}")
            print("=" * 60)

        return stats

    def _extract_policy(self):
        """Extract greedy policy from value function."""
        for s in range(self.n_states):
            q_values = [self._compute_action_value(s, a) for a in range(self.n_actions)]
            self.policy[s] = np.argmax(q_values)

    def get_action(self, state: int) -> int:
        """
        Get action from learned policy.

        Args:
            state: Current state

        Returns:
            Optimal action according to policy
        """
        return self.policy[state]

    def get_value_function(self) -> np.ndarray:
        """Return the learned value function."""
        return self.V.copy()

    def get_policy(self) -> np.ndarray:
        """Return the learned policy."""
        return self.policy.copy()

    def get_q_values(self) -> np.ndarray:
        """Compute and return Q-values for all state-action pairs."""
        Q = np.zeros((self.n_states, self.n_actions))
        for s in range(self.n_states):
            for a in range(self.n_actions):
                Q[s, a] = self._compute_action_value(s, a)
        return Q

    def evaluate_policy(self, env, n_episodes: int = 100, max_steps: int = 200,
                       seed: int = 42) -> Dict:
        """
        Evaluate the learned policy on the environment.

        Args:
            env: Environment to evaluate on
            n_episodes: Number of evaluation episodes
            max_steps: Maximum steps per episode
            seed: Random seed

        Returns:
            Evaluation statistics
        """
        np.random.seed(seed)

        episode_rewards = []
        episode_lengths = []
        successes = 0

        for ep in range(n_episodes):
            state, _ = env.reset(seed=seed + ep)
            total_reward = 0

            for step in range(max_steps):
                action = self.get_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                state = next_state

                if terminated:
                    if reward > 0:  # Reached goal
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
            'gamma': self.gamma,
            'theta': self.theta,
            'V': self.V.tolist(),
            'policy': self.policy.tolist(),
            'delta_history': self.delta_history,
            'converged': self.converged,
            'convergence_iteration': self.convergence_iteration
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str):
        """Load agent from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.V = np.array(data['V'])
        self.policy = np.array(data['policy'], dtype=np.int32)
        self.delta_history = data['delta_history']
        self.converged = data['converged']
        self.convergence_iteration = data['convergence_iteration']


class PolicyIterationAgent:
    """
    Policy Iteration agent for MDPs.

    Alternative DP method that alternates between:
    1. Policy Evaluation: Compute V^pi for current policy
    2. Policy Improvement: Update policy to be greedy w.r.t. V^pi
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        transition_model: Dict,
        gamma: float = 0.99,
        theta: float = 1e-6,
        max_iterations: int = 100,
        max_eval_iterations: int = 1000
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.P = transition_model
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.max_eval_iterations = max_eval_iterations

        self.V = np.zeros(n_states)
        self.policy = np.zeros(n_states, dtype=np.int32)

        self.value_history = []
        self.policy_history = []
        self.converged = False

    def _policy_evaluation(self) -> int:
        """
        Evaluate current policy until convergence.

        Returns:
            Number of iterations to converge
        """
        for iteration in range(self.max_eval_iterations):
            delta = 0.0

            for s in range(self.n_states):
                v_old = self.V[s]

                # Compute V(s) under current policy
                a = self.policy[s]
                v_new = 0.0
                for prob, next_state, reward, done in self.P[s][a]:
                    if done:
                        v_new += prob * reward
                    else:
                        v_new += prob * (reward + self.gamma * self.V[next_state])

                self.V[s] = v_new
                delta = max(delta, abs(v_new - v_old))

            if delta < self.theta:
                return iteration + 1

        return self.max_eval_iterations

    def _policy_improvement(self) -> bool:
        """
        Improve policy to be greedy w.r.t. current value function.

        Returns:
            True if policy changed, False if stable
        """
        policy_stable = True

        for s in range(self.n_states):
            old_action = self.policy[s]

            # Find best action
            q_values = []
            for a in range(self.n_actions):
                q = 0.0
                for prob, next_state, reward, done in self.P[s][a]:
                    if done:
                        q += prob * reward
                    else:
                        q += prob * (reward + self.gamma * self.V[next_state])
                q_values.append(q)

            self.policy[s] = np.argmax(q_values)

            if self.policy[s] != old_action:
                policy_stable = False

        return policy_stable

    def train(self, verbose: bool = True) -> Dict:
        """Run Policy Iteration."""
        if verbose:
            print("=" * 60)
            print("Starting Policy Iteration")
            print("=" * 60)

        start_time = time.time()

        for iteration in range(self.max_iterations):
            # Policy Evaluation
            eval_iters = self._policy_evaluation()
            self.value_history.append(self.V.copy())
            self.policy_history.append(self.policy.copy())

            # Policy Improvement
            stable = self._policy_improvement()

            if verbose:
                print(f"Iteration {iteration + 1}: Eval iterations = {eval_iters}, Policy stable = {stable}")

            if stable:
                self.converged = True
                break

        total_time = time.time() - start_time

        return {
            'algorithm': 'Policy Iteration',
            'converged': self.converged,
            'iterations': len(self.value_history),
            'total_time': total_time
        }

    def get_action(self, state: int) -> int:
        return self.policy[state]

    def get_value_function(self) -> np.ndarray:
        return self.V.copy()

    def get_policy(self) -> np.ndarray:
        return self.policy.copy()


if __name__ == "__main__":
    # Test with a simple MDP
    import sys
    sys.path.append('..')
    from env.gridworld import create_default_gridworld

    print("Testing Value Iteration Agent...")

    # Create environment
    env = create_default_gridworld('medium')

    # Create and train agent
    agent = ValueIterationAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        transition_model=env.get_transition_model(),
        gamma=0.99,
        theta=1e-6
    )

    stats = agent.train(verbose=True)

    # Evaluate
    eval_stats = agent.evaluate_policy(env, n_episodes=100)
    print(f"\nEvaluation: Mean reward = {eval_stats['mean_reward']:.2f}, Success rate = {eval_stats['success_rate']:.2%}")

    # Visualize
    env.reset()
    env.render(
        show_values=agent.get_value_function(),
        show_policy=agent.get_policy(),
        title="Value Iteration - Learned Policy"
    )

    import matplotlib.pyplot as plt
    plt.show()

    print("\nValue Iteration test complete!")
