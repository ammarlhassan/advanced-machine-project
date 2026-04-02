# RL GridWorld Benchmark

This repository is a compact reinforcement learning benchmark built around a custom GridWorld environment. It compares a model-based baseline, tabular control, a deep value baseline, and on-policy policy-gradient methods under a shared evaluation protocol.

The project is intentionally scoped. It is not a generic RL framework, a Gym wrapper collection, or a serving system. The point is to show careful engineering around a small benchmark: reproducible configs, a clean training/evaluation path, honest artifacts, and code that can be read end-to-end.

## What the project covers

- Custom GridWorld environment with deterministic and stochastic presets
- Reward-aware observation model for deep agents in addition to tabular position-index states
- Value Iteration, Q-Learning, Dueling Double DQN, REINFORCE, A2C, and PPO implementations
- Config-driven benchmark, ablation, and generalization runs with fixed multi-seed evaluation
- Saved run manifests with runtime metadata, config hashes, and generated tables and figures
- Controlled DQN extensions for observation ablations, prioritized replay, and n-step returns
- Failure-analysis outputs with representative traces and loop statistics
- Smoke-tested CLI for `benchmark`, `train`, `evaluate`, and `demo`

## Why this repo exists

Small RL repos often fail technical review for avoidable reasons: inconsistent scripts, hidden environment assumptions, missing evaluation protocol, or polished claims with no runnable path behind them. This repo is positioned as a reproducible benchmark instead.

That means the repo optimizes for:

- clear environment assumptions
- direct algorithm implementations rather than framework indirection
- repeatable benchmark runs
- honest reporting of what works well and what is less stable

## Repository layout

```text
.
├── configs/
├── docs/
├── src/rl_gridworld/
│   ├── agents/
│   ├── env/
│   ├── analysis.py
│   ├── benchmark.py
│   ├── cli.py
│   └── config.py
├── tests/
├── artifacts/reference_run/
└── archive/course_artifacts/
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

If you prefer the old `requirements.txt` flow:

```bash
python -m pip install -r requirements.txt
```

## Quickstart

Run the smoke benchmark:

```bash
rl-gridworld benchmark --config configs/smoke.yaml
```

Train one algorithm:

```bash
rl-gridworld train --config configs/smoke.yaml --algorithm dqn
```

Evaluate a saved run:

```bash
rl-gridworld evaluate --run-dir outputs/single_runs/<run_dir>
```

Render one saved policy as an ANSI episode trace:

```bash
rl-gridworld demo --run-dir outputs/single_runs/<run_dir>
```

## Benchmark presets

- `configs/medium_deterministic.yaml`: reference benchmark on a fixed medium GridWorld
- `configs/medium_stochastic.yaml`: robustness check with slip dynamics
- `configs/generalization_medium.yaml`: train on `medium_deterministic`, then evaluate on `medium_stochastic` and a held-out `medium_holdout` layout
- `configs/dqn_ablation.yaml`: observation and architecture ablation study for the DQN line
- `configs/smoke.yaml`: short CI and local verification config
- `configs/generalization_smoke.yaml` and `configs/dqn_ablation_smoke.yaml`: fast versions of the study configs

Each config defines:

- environment preset and stochasticity
- benchmark seeds
- evaluation episode count
- per-algorithm training settings
- optional transfer-evaluation environments

## Reference artifacts

Curated benchmark outputs live under [`artifacts/reference_run/`](artifacts/reference_run/). The reference run is generated from the same CLI used for normal benchmarking, not from a separate notebook or presentation script.

The artifact set includes:

- `summary.json`: aggregate metrics and per-seed results
- `failure_summary.json`: failure-rate oriented view of the same benchmark
- `failure_traces/*.json`
- `tables/aggregate_metrics.md`
- `tables/per_seed_metrics.csv`
- `figures/training_curves.png`
- `figures/sample_efficiency.png`
- `figures/benchmark_summary.png`
- `figures/dqn_state_visits.png`
- `figures/a2c_state_visits.png`
- `figures/ppo_state_visits.png`
- `figures/reinforce_state_visits.png`
- `figures/failure_state_visits.png`
- `figures/q_learning_state_visits.png`

Transfer-enabled runs also add `generalization_summary.json`.

Additional study artifacts live under [`artifacts/studies/`](artifacts/studies/):

- [`artifacts/studies/dqn_ablation/`](artifacts/studies/dqn_ablation)
- [`artifacts/studies/generalization_medium/`](artifacts/studies/generalization_medium)

### Reference medium benchmark

The checked-in reference run is [`artifacts/reference_run/medium_deterministic/`](artifacts/reference_run/medium_deterministic/).

Aggregate results from that run:

| Algorithm | Success Rate | Mean Reward | Mean Episode Length |
| --- | ---: | ---: | ---: |
| DQN | 1.00 | 10.77 | 14.0 |
| Q-Learning | 1.00 | 10.94 | 14.0 |
| Value Iteration | 1.00 | 9.44 | 14.0 |
| PPO | 0.33 | -1.69 | 138.0 |
| REINFORCE | 0.00 | -7.83 | 200.0 |
| A2C | 0.00 | -8.00 | 200.0 |

Those numbers are intentionally left as-is. After correcting the deep-agent observation model, DQN closes the task reliably and matches the strongest tabular baseline on this preset. PPO remains seed-sensitive, while REINFORCE and A2C are included as tested baselines but are not competitive here.

## Evaluation protocol

The benchmark path is intentionally simple:

1. Load a YAML preset.
2. Instantiate the environment from a named layout.
3. Train each enabled algorithm per seed.
4. Evaluate each trained policy for a fixed number of episodes.
5. Optionally evaluate the same saved policy on transfer environments.
6. Save raw run metrics, aggregate summaries, tables, representative failure traces, and figures.

For tabular methods, the state is the grid position. For deep methods, the observation adds reward-availability bits so collectible rewards remain observable during training and evaluation.

The benchmark is configured to compare:

- final reward
- success rate
- mean episode length
- wall-clock training time
- bootstrap confidence intervals on aggregate metrics
- per-seed outcomes and sample-efficiency curves

The algorithm suite is intentionally heterogeneous:

- `value_iteration`: model-based planning oracle for the environment design
- `q_learning`: tabular control baseline
- `dqn`: deep value baseline with replay, target network updates, Double DQN targets, and a dueling head
- `reinforce`: high-variance Monte Carlo policy-gradient baseline
- `a2c`: synchronous actor-critic baseline with rollout updates
- `ppo`: clipped policy-gradient baseline

The stronger DQN variants are treated as controlled study targets rather than as separate “headline” algorithms. The repo includes observation ablations, a vanilla DQN baseline, Double DQN, Dueling DQN, and a prioritized replay + n-step variant.

## Study commands

Run the DQN ablation study:

```bash
rl-gridworld benchmark --config configs/dqn_ablation.yaml
```

The curated ablation artifact is [`artifacts/studies/dqn_ablation/`](artifacts/studies/dqn_ablation/). Its main result is that the position-only deep observation is materially weaker than the reward-aware one on the medium benchmark, while the DQN architecture variants mostly close the task once observability is fixed.

Run the generalization study:

```bash
rl-gridworld benchmark --config configs/generalization_medium.yaml
```

The curated transfer artifact is [`artifacts/studies/generalization_medium/`](artifacts/studies/generalization_medium/). On that study:

- `q_learning` remains strongest across both `medium_stochastic` and the held-out `medium_holdout`
- `dqn` transfers reasonably to `medium_stochastic` but degrades sharply on `medium_holdout`
- the on-policy methods remain unstable enough that their failure traces are more informative than their averages

More detail is in [`docs/architecture.md`](docs/architecture.md) and [`docs/experiments.md`](docs/experiments.md).

## Limitations

- This is a small-state benchmark, not a claim about large-scale or continuous-control RL.
- The environment tracks collectible intermediate rewards during interaction. Deep agents observe that reward availability explicitly, but the Value Iteration transition model still ignores those collectible bonuses to avoid introducing reward-memory state into the planning MDP. That approximation is acceptable for this benchmark but should be read as an environment-design tradeoff, not as a general MDP pattern.
- REINFORCE is included because it is instructive and relevant, not because it dominates the benchmark. If it underperforms on a preset, the artifacts keep that result.
- DQN and A2C are modern discrete-control additions that fit this benchmark. More recent continuous-control or offline RL methods would add noise rather than signal here.
- On-policy methods remain sensitive to sparse rewards and budget on the medium preset. The repo keeps those failures visible instead of tuning them away for presentation.
- Recurrent PPO is intentionally not included in the main benchmark because there is no dedicated memory-task environment in the active repo surface yet. Adding it without a real POMDP benchmark would be decoration, not substance.
- There is no production-serving layer here by design.

The full limitation notes are in [`docs/limitations.md`](docs/limitations.md).

## Archived material

Older course-era reports, presentation assets, and legacy scripts were moved to [`archive/course_artifacts/`](archive/course_artifacts/). They are kept for provenance, but they are no longer the main interface to the project.
