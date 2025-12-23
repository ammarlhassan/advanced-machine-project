"""
Demo and Visualization Script
AIE322 Advanced ML Final Project

This script provides:
- Live visualization of trained agents
- GIF generation of agent behavior
- Side-by-side comparison demos
- Interactive environment exploration
"""

import sys
import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.gridworld import create_default_gridworld, GridWorldEnv, CellType, Action
from env.simple_gridworld import create_simple_gridworld
from agents.value_iteration import ValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce import REINFORCEAgent
from agents.ppo import PPOAgent


def visualize_episode(env, agent, max_steps: int = 100, delay: float = 0.3,
                     title: str = "Agent Episode"):
    """
    Visualize a single episode with the trained agent.

    Args:
        env: Environment
        agent: Trained agent with get_action method
        max_steps: Maximum steps
        delay: Delay between steps (seconds)
        title: Window title
    """
    state, _ = env.reset()
    env.render(title=f"{title} - Step 0")

    total_reward = 0

    for step in range(max_steps):
        # Get action from agent
        if hasattr(agent, 'get_action'):
            if hasattr(agent, 'policy') and isinstance(agent.policy, np.ndarray):
                action = agent.get_action(state)
            else:
                action = agent.get_action(state, training=False)
                if isinstance(action, tuple):
                    action = action[0]
        else:
            action = agent.policy[state]

        # Take action
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Render
        env.render(title=f"{title} - Step {step+1}, Reward: {total_reward:.2f}")
        plt.pause(delay)

        state = next_state

        if terminated or truncated:
            break

    print(f"Episode finished: {step+1} steps, Total reward: {total_reward:.2f}")
    return total_reward, step + 1


def create_episode_gif(env, agent, filepath: str, max_steps: int = 100,
                      fps: int = 5, title: str = "Agent Behavior"):
    """
    Create a GIF of agent behavior.

    Args:
        env: Environment
        agent: Trained agent
        filepath: Output GIF path
        max_steps: Maximum steps
        fps: Frames per second
        title: Title for frames
    """
    print(f"Generating GIF: {filepath}")

    frames = []
    state, _ = env.reset()

    # Capture initial frame
    fig, ax = plt.subplots(figsize=(8, 8))

    def render_frame(step, reward):
        ax.clear()

        # Draw grid
        n_rows, n_cols = env.n_rows, env.n_cols

        # Color mapping
        colors = {
            CellType.EMPTY: [1.0, 1.0, 1.0],
            CellType.WALL: [0.2, 0.2, 0.2],
            CellType.REWARD: [1.0, 0.84, 0.0],
            CellType.GOAL: [0.0, 0.8, 0.0],
            CellType.PIT: [0.8, 0.0, 0.0]
        }

        color_grid = np.zeros((n_rows, n_cols, 3))
        for i in range(n_rows):
            for j in range(n_cols):
                cell_type = env.grid[i, j]
                color_grid[i, j] = colors[cell_type]
                if (i, j) in env.collected_rewards:
                    color_grid[i, j] = [0.9, 0.9, 0.7]

        ax.imshow(color_grid, origin='upper')

        # Grid lines
        for i in range(n_rows + 1):
            ax.axhline(i - 0.5, color='black', linewidth=0.5)
        for j in range(n_cols + 1):
            ax.axvline(j - 0.5, color='black', linewidth=0.5)

        # Draw trajectory
        if len(env.trajectory) > 1:
            traj_y = [p[0] for p in env.trajectory]
            traj_x = [p[1] for p in env.trajectory]
            ax.plot(traj_x, traj_y, 'b--', alpha=0.5, linewidth=1)

        # Draw agent
        agent_circle = Circle((env.agent_pos[1], env.agent_pos[0]), 0.3,
                             color='blue', zorder=10)
        ax.add_patch(agent_circle)

        ax.set_title(f"{title}\nStep: {step}, Total Reward: {reward:.2f}", fontsize=14)
        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))

        fig.canvas.draw()
        # Use buffer_rgba() for macOS compatibility
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype='uint8')
        # Calculate actual buffer dimensions (handles Retina displays)
        buf_size = len(buf) // 4  # 4 bytes per pixel (RGBA)
        w, h = fig.canvas.get_width_height()
        # Check if buffer size matches expected dimensions
        if buf_size != w * h:
            # Retina display or different DPI - calculate actual dimensions
            scale = int(np.sqrt(buf_size / (w * h)))
            w, h = w * scale, h * scale
        image = buf.reshape(h, w, 4)[:, :, :3]  # Convert RGBA to RGB
        return image

    total_reward = 0
    frames.append(render_frame(0, total_reward))

    for step in range(max_steps):
        # Get action
        if hasattr(agent, 'get_action'):
            if hasattr(agent, 'policy') and isinstance(agent.policy, np.ndarray):
                action = agent.get_action(state)
            else:
                action = agent.get_action(state, training=False)
                if isinstance(action, tuple):
                    action = action[0]
        else:
            action = agent.policy[state]

        next_state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward

        frames.append(render_frame(step + 1, total_reward))

        state = next_state

        if terminated or truncated:
            # Add a few frames at the end
            for _ in range(3):
                frames.append(render_frame(step + 1, total_reward))
            break

    plt.close(fig)

    # Save as GIF
    import imageio
    imageio.mimsave(filepath, frames, fps=fps)
    print(f"GIF saved: {filepath}")


def create_comparison_gif(env, agents: dict, filepath: str, max_steps: int = 100,
                         fps: int = 5):
    """
    Create a side-by-side comparison GIF of multiple agents.

    Args:
        env: Environment
        agents: Dict mapping agent name to agent object
        filepath: Output GIF path
        max_steps: Maximum steps
        fps: Frames per second
    """
    print(f"Generating comparison GIF: {filepath}")

    n_agents = len(agents)
    fig, axes = plt.subplots(1, n_agents, figsize=(6 * n_agents, 6))

    if n_agents == 1:
        axes = [axes]

    # Initialize states for each agent
    states = {}
    envs = {}
    rewards = {}

    for name in agents:
        envs[name] = create_default_gridworld(
            'medium' if env.n_rows == 8 else 'small',
            seed=42
        )
        state, _ = envs[name].reset()
        states[name] = state
        rewards[name] = 0

    frames = []

    def render_all(step):
        for idx, (name, agent) in enumerate(agents.items()):
            ax = axes[idx]
            ax.clear()

            e = envs[name]
            n_rows, n_cols = e.n_rows, e.n_cols

            colors = {
                CellType.EMPTY: [1.0, 1.0, 1.0],
                CellType.WALL: [0.2, 0.2, 0.2],
                CellType.REWARD: [1.0, 0.84, 0.0],
                CellType.GOAL: [0.0, 0.8, 0.0],
                CellType.PIT: [0.8, 0.0, 0.0]
            }

            color_grid = np.zeros((n_rows, n_cols, 3))
            for i in range(n_rows):
                for j in range(n_cols):
                    cell_type = e.grid[i, j]
                    color_grid[i, j] = colors[cell_type]
                    if (i, j) in e.collected_rewards:
                        color_grid[i, j] = [0.9, 0.9, 0.7]

            ax.imshow(color_grid, origin='upper')

            for i in range(n_rows + 1):
                ax.axhline(i - 0.5, color='black', linewidth=0.5)
            for j in range(n_cols + 1):
                ax.axvline(j - 0.5, color='black', linewidth=0.5)

            if len(e.trajectory) > 1:
                traj_y = [p[0] for p in e.trajectory]
                traj_x = [p[1] for p in e.trajectory]
                ax.plot(traj_x, traj_y, 'b--', alpha=0.5, linewidth=1)

            agent_circle = Circle((e.agent_pos[1], e.agent_pos[0]), 0.3,
                                 color='blue', zorder=10)
            ax.add_patch(agent_circle)

            ax.set_title(f"{name}\nReward: {rewards[name]:.2f}", fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(f"Step {step}", fontsize=14, fontweight='bold')
        fig.tight_layout()

        fig.canvas.draw()
        # Use buffer_rgba() for macOS compatibility
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype='uint8')
        # Calculate actual buffer dimensions (handles Retina displays)
        buf_size = len(buf) // 4  # 4 bytes per pixel (RGBA)
        w, h = fig.canvas.get_width_height()
        # Check if buffer size matches expected dimensions
        if buf_size != w * h:
            # Retina display or different DPI - calculate actual dimensions
            scale = int(np.sqrt(buf_size / (w * h)))
            w, h = w * scale, h * scale
        image = buf.reshape(h, w, 4)[:, :, :3]  # Convert RGBA to RGB
        return image

    frames.append(render_all(0))

    active_agents = set(agents.keys())

    for step in range(max_steps):
        for name, agent in agents.items():
            if name not in active_agents:
                continue

            e = envs[name]
            s = states[name]

            # Get action
            if hasattr(agent, 'get_action'):
                if hasattr(agent, 'policy') and isinstance(agent.policy, np.ndarray):
                    action = agent.get_action(s)
                else:
                    action = agent.get_action(s, training=False)
                    if isinstance(action, tuple):
                        action = action[0]
            else:
                action = agent.policy[s]

            next_state, reward, terminated, truncated, _ = e.step(action)
            rewards[name] += reward
            states[name] = next_state

            if terminated or truncated:
                active_agents.discard(name)

        frames.append(render_all(step + 1))

        if not active_agents:
            for _ in range(3):
                frames.append(render_all(step + 1))
            break

    plt.close(fig)

    import imageio
    imageio.mimsave(filepath, frames, fps=fps)
    print(f"Comparison GIF saved: {filepath}")


def demo_all_agents(env_size: str = 'medium', models_dir: str = None):
    """
    Demo all trained agents one by one.

    Args:
        env_size: Environment size
        models_dir: Directory containing saved models
    """
    env = create_default_gridworld(env_size)

    agents = {}

    # Load Value Iteration
    print("\n" + "="*50)
    print("Loading Value Iteration agent...")
    vi_agent = ValueIterationAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space(),
        transition_model=env.get_transition_model()
    )
    vi_agent.train(verbose=False)
    agents['Value Iteration'] = vi_agent

    # Load Q-Learning
    print("Loading Q-Learning agent...")
    ql_agent = QLearningAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space()
    )
    ql_agent.train(env, n_episodes=500, verbose=False)
    agents['Q-Learning'] = ql_agent

    # Load REINFORCE
    print("Loading REINFORCE agent...")
    rf_agent = REINFORCEAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space()
    )
    rf_agent.train(env, n_episodes=500, verbose=False)
    agents['REINFORCE'] = rf_agent

    # Load PPO
    print("Loading PPO agent...")
    ppo_agent = PPOAgent(
        n_states=env.get_state_space(),
        n_actions=env.get_action_space()
    )
    ppo_agent.train(env, n_episodes=500, verbose=False)
    agents['PPO'] = ppo_agent

    print("\n" + "="*50)
    print("Starting demos...")
    print("="*50)

    for name, agent in agents.items():
        print(f"\n--- {name} ---")
        input("Press Enter to watch episode...")
        env_demo = create_default_gridworld(env_size)
        visualize_episode(env_demo, agent, title=name)
        env_demo.close()

    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Demo trained agents')
    parser.add_argument('--env_size', type=str, default='medium',
                       choices=['small', 'medium', 'large'])
    parser.add_argument('--models_dir', type=str, default=None,
                       help='Directory with saved models')
    parser.add_argument('--output_dir', type=str, default='assets',
                       help='Output directory for GIFs')
    parser.add_argument('--mode', type=str, default='live',
                       choices=['live', 'gif', 'comparison'],
                       help='Demo mode')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == 'live':
        demo_all_agents(args.env_size, args.models_dir)

    elif args.mode == 'gif':
        print("Generating individual agent GIFs...")

        # Use simple_gridworld (same as training)
        env = create_simple_gridworld(args.env_size, seed=42)

        # Load or train agents
        if args.models_dir:
            print(f"Loading models from {args.models_dir}...")
            # Load saved models
            vi_path = os.path.join(args.models_dir, 'models', 'value_iteration.json')
            ql_path = os.path.join(args.models_dir, 'models', 'q_learning.json')
            ppo_path = os.path.join(args.models_dir, 'models', 'ppo.pt')
            
            vi_agent = ValueIterationAgent(
                n_states=env.get_state_space(),
                n_actions=env.get_action_space(),
                transition_model=env.get_transition_model()
            )
            if os.path.exists(vi_path):
                vi_agent.load(vi_path)
            else:
                print("Value Iteration model not found, training...")
                vi_agent.train(verbose=False)
            
            ql_agent = QLearningAgent(
                n_states=env.get_state_space(),
                n_actions=env.get_action_space()
            )
            if os.path.exists(ql_path):
                ql_agent.load(ql_path)
            else:
                print("Q-Learning model not found, training...")
                ql_agent.train(env, n_episodes=1000, verbose=False)
            
            ppo_agent = PPOAgent(
                n_states=env.get_state_space(),
                n_actions=env.get_action_space(),
                hidden_size=32  # Match training configuration
            )
            if os.path.exists(ppo_path):
                ppo_agent.load(ppo_path)
            else:
                print("PPO model not found, training...")
                ppo_agent.train(env, n_episodes=1000, verbose=False)
        else:
            print("No models directory specified, training fresh agents...")
            # Quick train agents for demo
            vi_agent = ValueIterationAgent(
                n_states=env.get_state_space(),
                n_actions=env.get_action_space(),
                transition_model=env.get_transition_model()
            )
            vi_agent.train(verbose=False)

            ql_agent = QLearningAgent(
                n_states=env.get_state_space(),
                n_actions=env.get_action_space()
            )
            ql_agent.train(env, n_episodes=1000, verbose=False)

            ppo_agent = PPOAgent(
                n_states=env.get_state_space(),
                n_actions=env.get_action_space(),
                hidden_size=32  # Match training configuration
            )
            ppo_agent.train(env, n_episodes=1000, verbose=False)

        agents = {
            'Value Iteration': vi_agent,
            'Q-Learning': ql_agent,
            'PPO': ppo_agent
        }

        for name, agent in agents.items():
            env_gif = create_simple_gridworld(args.env_size, seed=42)
            filepath = os.path.join(args.output_dir, f'{name.lower().replace(" ", "_")}.gif')
            print(f"Generating GIF: {filepath}")
            create_episode_gif(env_gif, agent, filepath, title=name)

    elif args.mode == 'comparison':
        print("Generating comparison GIF...")

        env = create_default_gridworld(args.env_size)

        vi_agent = ValueIterationAgent(
            n_states=env.get_state_space(),
            n_actions=env.get_action_space(),
            transition_model=env.get_transition_model()
        )
        vi_agent.train(verbose=False)

        ql_agent = QLearningAgent(
            n_states=env.get_state_space(),
            n_actions=env.get_action_space()
        )
        ql_agent.train(env, n_episodes=500, verbose=False)

        ppo_agent = PPOAgent(
            n_states=env.get_state_space(),
            n_actions=env.get_action_space()
        )
        ppo_agent.train(env, n_episodes=500, verbose=False)

        agents = {
            'Value Iteration': vi_agent,
            'Q-Learning': ql_agent,
            'PPO': ppo_agent
        }

        filepath = os.path.join(args.output_dir, 'comparison.gif')
        create_comparison_gif(env, agents, filepath)

    print("\nDemo complete!")


if __name__ == '__main__':
    main()
