# Architecture

The repo is organized around one package and one benchmark path.

## Package structure

- `rl_gridworld.env`
  Rebuilds the custom environment, preset layouts, transition model generation, rendering, validation, and the observation contract used by deep agents.
- `rl_gridworld.agents`
  Contains direct implementations of Value Iteration, Q-Learning, Dueling Double DQN, REINFORCE, A2C, and PPO, plus the controlled DQN extensions used in the ablation study.
- `rl_gridworld.config`
  Loads YAML benchmark presets into typed dataclasses.
- `rl_gridworld.benchmark`
  Owns the canonical train/evaluate/save flow for single runs, multi-seed benchmarks, ablations, and transfer evaluation.
- `rl_gridworld.analysis`
  Generates benchmark figures, sample-efficiency plots, transfer summaries, and markdown/CSV tables from saved metrics.
- `rl_gridworld.cli`
  Exposes `benchmark`, `train`, `evaluate`, `demo`, and `show-config`.

## Data flow

1. A CLI command resolves a YAML config.
2. The environment preset is instantiated and validated.
3. Tabular agents receive position-index states, while deep agents receive a richer observation that concatenates position with reward-availability features.
4. An agent is created from the algorithm section of the config. Config aliases can map multiple study entries onto the same agent type.
5. Training metrics and evaluation metrics are saved with a per-run manifest that includes runtime metadata and a config hash.
6. Optional transfer-evaluation environments reuse the saved policy and evaluate it on different layouts or dynamics.
7. Multi-seed benchmark runs are aggregated into summary artifacts, per-seed tables, and failure-analysis outputs.
8. Figures are generated from the same stored metrics.

## Output layout

A single-run training command writes:

- `manifest.json`
- `metrics.json`
- `agent.json` or `agent.pt`

A benchmark command writes:

- `summary.json`
- `generalization_summary.json` when transfer evaluation is enabled
- `failure_summary.json`
- `tables/`
- `failure_traces/`
- `figures/`
- `runs/<algorithm>/seed_<n>/...`

## Design decisions

- `src/` layout was chosen so packaging, tests, and editable installs all use the same import path.
- The environment is custom rather than Gym-based because the goal is to inspect the full pipeline, including transition-model generation for DP baselines.
- DQN, A2C, and PPO use an observation vector that includes reward availability. Without that, the environment is partially observable once intermediate rewards are collected.
- The benchmark accepts algorithm aliases so ablations can compare multiple DQN variants without duplicating codepaths.
- Prioritized replay plus n-step DQN was added as a controlled extension of the existing DQN line rather than as a new headline method.
- DQN and A2C were added because they expand the benchmark into modern deep value and actor-critic territory without changing the task family.
- The CLI writes explicit manifests so saved outputs can be reloaded without relying on shell history or undocumented conventions.
- The manifests capture runtime metadata and config hashes so benchmark artifacts remain attributable after the fact.
- Actor-Critic was not kept on the public benchmark path because the previous checked-in results did not support it.
