"""
Plotting and Visualization Utilities
AIE322 Advanced ML Final Project

This module provides comprehensive plotting functions for:
- Training curves (reward vs episodes)
- Convergence plots (for DP algorithms)
- Algorithm comparisons
- Value function heatmaps
- Policy visualization
- State visitation heatmaps
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import os
import json


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def smooth_curve(data: List[float], window: int = 100) -> np.ndarray:
    """Apply moving average smoothing to data."""
    if len(data) < window:
        window = len(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')


def plot_training_curves(
    results: Dict[str, Dict],
    title: str = "Training Progress",
    save_path: str = None,
    figsize: Tuple[int, int] = (12, 5),
    smooth: bool = True,
    window: int = 50
):
    """
    Plot training reward curves for multiple algorithms.

    Args:
        results: Dict mapping algorithm name to metrics dict
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        smooth: Whether to apply smoothing
        window: Smoothing window size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    # Plot 1: Episode Rewards
    ax1 = axes[0]
    for idx, (name, metrics) in enumerate(results.items()):
        if 'episode_rewards' in metrics:
            rewards = metrics['episode_rewards']
            episodes = range(1, len(rewards) + 1)

            if smooth and len(rewards) > window:
                smoothed = smooth_curve(rewards, window)
                ax1.plot(range(window, len(rewards) + 1), smoothed,
                        label=f'{name} (smoothed)', color=colors[idx], linewidth=2)
                ax1.plot(episodes, rewards, alpha=0.2, color=colors[idx])
            else:
                ax1.plot(episodes, rewards, label=name, color=colors[idx], linewidth=1.5)

    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Episode Reward', fontsize=12)
    ax1.set_title('Reward vs Episodes', fontsize=14)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Moving Average Reward
    ax2 = axes[1]
    for idx, (name, metrics) in enumerate(results.items()):
        if 'episode_rewards' in metrics:
            rewards = metrics['episode_rewards']
            # Compute cumulative mean
            cumulative_mean = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
            ax2.plot(range(1, len(rewards) + 1), cumulative_mean,
                    label=name, color=colors[idx], linewidth=2)

    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Cumulative Mean Reward', fontsize=12)
    ax2.set_title('Learning Progress (Cumulative Mean)', fontsize=14)
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_convergence(
    delta_history: List[float],
    title: str = "Value Iteration Convergence",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 5),
    log_scale: bool = True
):
    """
    Plot convergence of Dynamic Programming algorithms.

    Args:
        delta_history: List of max value changes per iteration
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        log_scale: Whether to use log scale for y-axis
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    iterations = range(1, len(delta_history) + 1)

    # Linear scale
    axes[0].plot(iterations, delta_history, 'b-', linewidth=2, marker='o',
                markersize=3, alpha=0.7)
    axes[0].axhline(y=1e-6, color='r', linestyle='--', label='Threshold (1e-6)')
    axes[0].set_xlabel('Iteration', fontsize=12)
    axes[0].set_ylabel('Max Value Change (Δ)', fontsize=12)
    axes[0].set_title('Convergence (Linear Scale)', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Log scale
    axes[1].semilogy(iterations, delta_history, 'b-', linewidth=2, marker='o',
                    markersize=3, alpha=0.7)
    axes[1].axhline(y=1e-6, color='r', linestyle='--', label='Threshold (1e-6)')
    axes[1].set_xlabel('Iteration', fontsize=12)
    axes[1].set_ylabel('Max Value Change (Δ)', fontsize=12)
    axes[1].set_title('Convergence (Log Scale)', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_value_heatmap(
    values: np.ndarray,
    grid_shape: Tuple[int, int],
    walls: List[Tuple[int, int]] = None,
    title: str = "Value Function Heatmap",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = 'RdYlGn'
):
    """
    Plot heatmap of value function on gridworld.

    Args:
        values: 1D array of state values
        grid_shape: (rows, cols) of the grid
        walls: List of wall positions to mask
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        cmap: Colormap
    """
    n_rows, n_cols = grid_shape
    value_grid = values.reshape(grid_shape)

    # Mask walls
    if walls:
        mask = np.zeros(grid_shape, dtype=bool)
        for wall in walls:
            mask[wall] = True
        value_grid = np.ma.array(value_grid, mask=mask)

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(value_grid, cmap=cmap, origin='upper')
    cbar = plt.colorbar(im, ax=ax, label='State Value V(s)')

    # Add value annotations
    for i in range(n_rows):
        for j in range(n_cols):
            if walls and (i, j) in walls:
                ax.text(j, i, 'X', ha='center', va='center',
                       fontsize=12, color='white', fontweight='bold')
            else:
                val = values[i * n_cols + j]
                color = 'white' if abs(val) > (values.max() - values.min()) / 2 else 'black'
                ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                       fontsize=9, color=color)

    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))

    # Grid lines
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_policy(
    policy: np.ndarray,
    grid_shape: Tuple[int, int],
    walls: List[Tuple[int, int]] = None,
    goal: Tuple[int, int] = None,
    start: Tuple[int, int] = None,
    title: str = "Learned Policy",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 8)
):
    """
    Plot learned policy as arrows on gridworld.

    Args:
        policy: 1D array of actions (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)
        grid_shape: (rows, cols) of the grid
        walls: List of wall positions
        goal: Goal position
        start: Start position
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    n_rows, n_cols = grid_shape

    # Arrow directions
    arrow_dx = {0: 0, 1: 0, 2: -0.3, 3: 0.3}  # UP, DOWN, LEFT, RIGHT
    arrow_dy = {0: -0.3, 1: 0.3, 2: 0, 3: 0}

    fig, ax = plt.subplots(figsize=figsize)

    # Create background grid
    grid = np.ones((n_rows, n_cols, 3))  # White background

    # Mark special cells
    if walls:
        for w in walls:
            grid[w] = [0.3, 0.3, 0.3]  # Dark gray for walls

    if goal:
        grid[goal] = [0.2, 0.8, 0.2]  # Green for goal

    if start:
        grid[start] = [0.2, 0.2, 0.8]  # Blue for start

    ax.imshow(grid, origin='upper')

    # Draw policy arrows
    for i in range(n_rows):
        for j in range(n_cols):
            if walls and (i, j) in walls:
                continue
            if goal and (i, j) == goal:
                ax.text(j, i, 'G', ha='center', va='center',
                       fontsize=16, color='white', fontweight='bold')
                continue
            if start and (i, j) == start:
                ax.text(j, i, 'S', ha='center', va='center',
                       fontsize=16, color='white', fontweight='bold')

            action = policy[i * n_cols + j]
            dx = arrow_dx[action]
            dy = arrow_dy[action]

            ax.arrow(j - dx/2, i - dy/2, dx, dy,
                    head_width=0.2, head_length=0.1,
                    fc='black', ec='black', linewidth=1.5)

    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))

    # Grid lines
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='white', edgecolor='black', label='Empty'),
        mpatches.Patch(facecolor=[0.3, 0.3, 0.3], edgecolor='black', label='Wall'),
        mpatches.Patch(facecolor=[0.2, 0.8, 0.2], edgecolor='black', label='Goal'),
        mpatches.Patch(facecolor=[0.2, 0.2, 0.8], edgecolor='black', label='Start'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_state_visitation(
    visits: np.ndarray,
    grid_shape: Tuple[int, int],
    title: str = "State Visitation Heatmap",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 8),
    log_scale: bool = True
):
    """
    Plot state visitation frequency heatmap.

    Args:
        visits: 1D array of visitation counts
        grid_shape: (rows, cols) of the grid
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        log_scale: Whether to use log scale
    """
    n_rows, n_cols = grid_shape
    visit_grid = visits.reshape(grid_shape)

    if log_scale:
        visit_grid = np.log1p(visit_grid)  # log(1 + x) for handling zeros

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(visit_grid, cmap='YlOrRd', origin='upper')
    label = 'Log(1 + Visits)' if log_scale else 'Visits'
    cbar = plt.colorbar(im, ax=ax, label=label)

    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_algorithm_comparison(
    results: Dict[str, Dict],
    metrics: List[str] = ['mean_reward', 'success_rate', 'training_time'],
    title: str = "Algorithm Comparison",
    save_path: str = None,
    figsize: Tuple[int, int] = (14, 5)
):
    """
    Create bar chart comparing algorithms on multiple metrics.

    Args:
        results: Dict mapping algorithm name to eval stats
        metrics: List of metrics to compare
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)

    if n_metrics == 1:
        axes = [axes]

    algorithms = list(results.keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(algorithms)))

    metric_labels = {
        'mean_reward': 'Mean Reward',
        'std_reward': 'Std Reward',
        'success_rate': 'Success Rate (%)',
        'training_time': 'Training Time (s)',
        'mean_length': 'Mean Episode Length'
    }

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = []

        for algo in algorithms:
            if metric in results[algo]:
                val = results[algo][metric]
                if metric == 'success_rate':
                    val *= 100  # Convert to percentage
                values.append(val)
            else:
                values.append(0)

        bars = ax.bar(algorithms, values, color=colors)

        ax.set_ylabel(metric_labels.get(metric, metric), fontsize=11)
        ax.set_title(metric_labels.get(metric, metric), fontsize=12)
        ax.tick_params(axis='x', rotation=45)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_ppo_ablation(
    ablation_results: Dict[str, Dict],
    title: str = "PPO Ablation Study",
    save_path: str = None,
    figsize: Tuple[int, int] = (14, 5)
):
    """
    Plot PPO ablation study results.

    Args:
        ablation_results: Dict from run_ablation_study()
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    colors = plt.cm.Set2(np.linspace(0, 1, len(ablation_results)))

    # Plot 1: Training curves
    ax1 = axes[0]
    for idx, (name, result) in enumerate(ablation_results.items()):
        rewards = result['episode_rewards']
        smoothed = smooth_curve(rewards, 50)
        ax1.plot(range(50, len(rewards) + 1), smoothed,
                label=name, color=colors[idx], linewidth=2)

    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward (Smoothed)')
    ax1.set_title('Training Progress')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Final Performance
    ax2 = axes[1]
    names = list(ablation_results.keys())
    final_rewards = [ablation_results[n]['eval_mean_reward'] for n in names]
    bars = ax2.bar(range(len(names)), final_rewards, color=colors)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels([n.replace('PPO', '').strip() for n in names], rotation=45, ha='right')
    ax2.set_ylabel('Mean Reward')
    ax2.set_title('Final Performance')

    # Plot 3: Success Rate
    ax3 = axes[2]
    success_rates = [ablation_results[n]['eval_success_rate'] * 100 for n in names]
    bars = ax3.bar(range(len(names)), success_rates, color=colors)
    ax3.set_xticks(range(len(names)))
    ax3.set_xticklabels([n.replace('PPO', '').strip() for n in names], rotation=45, ha='right')
    ax3.set_ylabel('Success Rate (%)')
    ax3.set_title('Success Rate')

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def generate_all_plots(results_dir: str, output_dir: str = None):
    """
    Generate all plots from saved results.

    Args:
        results_dir: Directory containing metrics JSON files
        output_dir: Directory to save plots (defaults to results_dir/figures)
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, 'figures')
    os.makedirs(output_dir, exist_ok=True)

    # Load metrics
    metrics_dir = os.path.join(results_dir, 'metrics')

    results = {}
    eval_stats = {}

    for algo in ['value_iteration', 'q_learning', 'reinforce', 'ppo', 'actor_critic']:
        # Try both naming conventions
        filepath = os.path.join(metrics_dir, f'{algo}_metrics.json')
        if not os.path.exists(filepath):
            filepath = os.path.join(metrics_dir, f'{algo}.json')
        
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                metrics = json.load(f)
                results[algo] = metrics
                if 'eval_stats' in metrics:
                    eval_stats[algo] = metrics['eval_stats']

    # Generate plots
    if results:
        # Training curves
        training_data = {k: v for k, v in results.items() if 'episode_rewards' in v}
        if training_data:
            plot_training_curves(
                training_data,
                title="Training Progress - All Algorithms",
                save_path=os.path.join(output_dir, 'training_curves.png')
            )

        # Convergence plot for Value Iteration
        if 'value_iteration' in results and 'delta_history' in results['value_iteration']:
            plot_convergence(
                results['value_iteration']['delta_history'],
                title="Value Iteration Convergence",
                save_path=os.path.join(output_dir, 'convergence.png')
            )

        # Value heatmaps
        for algo in results:
            if 'value_function' in results[algo]:
                values = np.array(results[algo]['value_function'])
                n_states = len(values)
                grid_size = int(np.sqrt(n_states))
                if grid_size * grid_size == n_states:
                    plot_value_heatmap(
                        values,
                        (grid_size, grid_size),
                        title=f"{algo} - Value Function",
                        save_path=os.path.join(output_dir, f'{algo}_values.png')
                    )

        # Algorithm comparison
        if eval_stats:
            plot_algorithm_comparison(
                eval_stats,
                title="Algorithm Comparison",
                save_path=os.path.join(output_dir, 'comparison.png')
            )

    plt.close('all')
    print(f"\nAll plots saved to: {output_dir}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
        generate_all_plots(results_dir)
    else:
        print("Usage: python plotting.py <results_directory>")
        print("\nGenerating example plots...")

        # Generate example data
        np.random.seed(42)

        # Example training curves
        example_results = {
            'Q-Learning': {
                'episode_rewards': np.cumsum(np.random.randn(1000) * 0.5) + np.linspace(-50, 10, 1000)
            },
            'REINFORCE': {
                'episode_rewards': np.cumsum(np.random.randn(1000) * 0.7) + np.linspace(-50, 8, 1000)
            },
            'PPO': {
                'episode_rewards': np.cumsum(np.random.randn(1000) * 0.3) + np.linspace(-50, 12, 1000)
            }
        }

        plot_training_curves(example_results, title="Example Training Curves")

        # Example convergence
        delta = [10 * 0.7**i + np.random.randn() * 0.1 for i in range(50)]
        plot_convergence(delta, title="Example Convergence Plot")

        # Example value heatmap
        values = np.random.randn(64) * 5
        plot_value_heatmap(values, (8, 8), title="Example Value Heatmap")

        plt.show()
