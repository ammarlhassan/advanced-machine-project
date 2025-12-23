# Reinforcement Learning Game from Scratch

## AIE322 Advanced ML Final Project
### Alamein University - Faculty of Computer Science & Engineering

---

## Project Overview

This project implements a complete reinforcement learning framework for training agents to navigate a GridWorld environment. We implement and compare three fundamental RL algorithm categories plus a bonus extension:

1. **Dynamic Programming**: Value Iteration
2. **Temporal Difference**: Q-Learning
3. **Policy Gradient**: REINFORCE with baseline
4. **Bonus Extension**: PPO with Generalized Advantage Estimation (GAE)

## Repository Structure

```
├── env/                    # Environment implementations
│   ├── __init__.py
│   └── gridworld.py       # GridWorld environment with obstacles, rewards, goals
│
├── agents/                 # RL algorithm implementations
│   ├── __init__.py
│   ├── value_iteration.py # Dynamic Programming (Value Iteration)
│   ├── q_learning.py      # Temporal Difference (Q-Learning, SARSA)
│   ├── reinforce.py       # Policy Gradient (REINFORCE, Actor-Critic)
│   └── ppo.py             # BONUS: PPO with GAE
│
├── train/                  # Training scripts
│   ├── __init__.py
│   └── train_all.py       # Main training script for all algorithms
│
├── eval/                   # Evaluation and visualization
│   ├── __init__.py
│   ├── plotting.py        # Plotting utilities
│   └── demo.py            # Demo and GIF generation
│
├── tests/                  # Unit tests
│   └── test_env.py        # Environment tests
│
├── reports/                # Final report and documentation
│   └── final_report.md    # Full project report
│
├── assets/                 # Generated figures and GIFs
│
├── config.py              # Configuration management
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

```bash
# Clone or navigate to project directory
cd "ADV Project"

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Train All Algorithms

```bash
# Train all algorithms with default settings
python train/train_all.py --env_size medium --seed 42

# Quick training (fewer episodes)
python train/train_all.py --env_size small --n_episodes 500

# Full training
python train/train_all.py --env_size medium --n_episodes 2000
```

### Generate Visualizations

```bash
# Generate all plots from results
python eval/plotting.py results/run_YYYYMMDD_HHMMSS

# Live demo of trained agents
python eval/demo.py --mode live

# Generate GIFs
python eval/demo.py --mode gif --output_dir assets

# Comparison GIF
python eval/demo.py --mode comparison
```

### Test Environment

```bash
# Run environment tests
python -m pytest tests/

# Interactive environment test
python env/gridworld.py
```

## Algorithms Implemented

### 1. Value Iteration (Dynamic Programming)

**File**: `agents/value_iteration.py`

Value Iteration computes the optimal value function through iterative Bellman updates:

```
V(s) ← max_a Σ P(s'|s,a) [R(s,a,s') + γV(s')]
```

**Key Features**:
- Requires full model of environment (transition probabilities)
- Guaranteed convergence to optimal policy
- Complexity: O(|S|²|A|) per iteration

### 2. Q-Learning (Temporal Difference)

**File**: `agents/q_learning.py`

Q-Learning is an off-policy TD control algorithm:

```
Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]
```

**Key Features**:
- Model-free (learns from experience)
- Off-policy (can learn optimal Q* with any exploration policy)
- ε-greedy exploration with decay

### 3. REINFORCE (Policy Gradient)

**File**: `agents/reinforce.py`

REINFORCE directly optimizes the policy using Monte Carlo returns:

```
θ ← θ + α ∇_θ log π_θ(a|s) G_t
```

**Key Features**:
- Parameterized policy (neural network)
- Optional baseline for variance reduction
- Entropy bonus for exploration

### 4. PPO + GAE (Bonus Extension)

**File**: `agents/ppo.py`

Proximal Policy Optimization with Generalized Advantage Estimation:

```
L^CLIP = min(r(θ)A, clip(r(θ), 1-ε, 1+ε)A)
A^GAE = Σ (γλ)^l δ_{t+l}
```

**Key Features**:
- Clipped surrogate objective for stable updates
- GAE for low-variance advantage estimates
- Multiple epochs per rollout
- State-of-the-art sample efficiency

## GridWorld Environment

### State Space
- 2D grid (configurable size: 5×5, 8×8, 12×12)
- State represented as (row, col) or flattened index

### Action Space
- 4 discrete actions: UP (0), DOWN (1), LEFT (2), RIGHT (3)

### Cell Types
- **Empty**: Normal traversable cell (reward: -0.04)
- **Wall**: Impassable obstacle
- **Reward**: Collectible (reward: +0.5 to +1.0)
- **Goal**: Terminal state (reward: +10.0)
- **Pit**: Terminal state (reward: -5.0)

### API

```python
from env.gridworld import create_default_gridworld

env = create_default_gridworld('medium')  # 'small', 'medium', 'large'

state, info = env.reset()
next_state, reward, terminated, truncated, info = env.step(action)
env.render()
```

## Configuration

All hyperparameters are centralized in `config.py`:

```python
from config import get_config

# Default configuration
config = get_config('default')

# Fast testing
config = get_config('fast')

# Thorough training
config = get_config('thorough')
```

## Results

After training, results are saved to `results/run_YYYYMMDD_HHMMSS/`:

```
results/
├── configs.json           # Training configurations
├── summary.json           # Final performance summary
├── models/                # Saved model weights
├── metrics/               # Detailed training metrics
└── figures/               # Generated plots
```

### Key Metrics

| Algorithm | Mean Reward | Success Rate | Training Time |
|-----------|-------------|--------------|---------------|
| Value Iteration | ~8.5 | ~95% | <1s |
| Q-Learning | ~7.5 | ~85% | ~10s |
| REINFORCE | ~6.5 | ~75% | ~30s |
| PPO+GAE | ~8.0 | ~90% | ~45s |

*Results may vary based on seed and hyperparameters*

## Reproducibility

All experiments use fixed random seeds for reproducibility:

```python
# Set seed
seed = 42

# Results will be identical across runs
python train/train_all.py --seed 42
```

## Bonus Extension: PPO + GAE

The PPO implementation includes:

1. **Clipped Objective**: Prevents destructive policy updates
2. **GAE**: Balances bias-variance in advantage estimation
3. **Multiple Epochs**: Efficient use of collected experience
4. **Ablation Study**: Compare different λ and ε values

Run ablation study:

```python
from agents.ppo import run_ablation_study
from env.gridworld import create_default_gridworld

env = create_default_gridworld('medium')
results = run_ablation_study(env, n_episodes=500)
```

## Common Issues

### Matplotlib Backend
If rendering doesn't work:
```python
import matplotlib
matplotlib.use('TkAgg')  # or 'Agg' for non-interactive
```

### CUDA Memory
For GPU training with PPO:
```python
agent = PPOAgent(..., device='cpu')  # Force CPU if GPU issues
```

## References

1. Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction.
2. Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
3. Schulman, J., et al. (2016). High-Dimensional Continuous Control Using GAE. ICLR.
4. Mnih, V., et al. (2015). Human-level control through deep RL. Nature.

## Authors

AIE322 Advanced ML - Final Project Team

## License

This project is for educational purposes as part of AIE322 coursework.
