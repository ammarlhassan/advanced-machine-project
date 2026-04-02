# Experiments

## Presets

### `medium_deterministic`

Reference benchmark on the medium layout with deterministic transitions. This is the main comparison preset and the one used for curated artifacts.

### `medium_stochastic`

Same layout family with slip dynamics enabled. This is not a domain shift benchmark; it is a small robustness check on the same task family.

### `generalization_medium`

Train on the deterministic medium layout, then evaluate the saved policies on `medium_stochastic` and `medium_holdout`. This is the main robustness/generalization config.

### `dqn_ablation`

Compare observation choices and DQN design variants on the same medium deterministic task. This is the main ablation config.

### `smoke`

Short-run preset used for CI and local sanity checks. It exists to prove the full pipeline runs, not to establish performance.

## Metric policy

The benchmark records:

- train-time wall clock
- mean evaluation reward
- evaluation success rate
- mean evaluation episode length
- bootstrap confidence intervals for aggregate metrics
- per-seed benchmark rows and markdown summary tables
- algorithm-specific training traces such as TD error, entropy, PPO clip fraction, DQN loss, or Value Iteration deltas
- representative failure traces and loop statistics for unstable policies

The aggregate summary is computed across configured seeds and stored as JSON so the plotted figures are reproducible from saved artifacts.

## Reference run workflow

```bash
rl-gridworld benchmark --config configs/medium_deterministic.yaml --output-root artifacts/reference_run
```

That command produces the same artifact schema as any other benchmark run. There is no separate notebook-only evaluation path.

## Study workflows

### DQN ablations

```bash
rl-gridworld benchmark --config configs/dqn_ablation.yaml --output-root outputs/studies
```

The main ablation comparisons are:

- position-only vs reward-aware observations
- vanilla DQN vs Double DQN vs Dueling DQN
- Double Dueling DQN vs prioritized replay + n-step DQN

This study exists to answer a concrete modeling question: how much of the performance gap comes from making the environment properly observable to deep agents, and how much comes from the DQN architecture itself?

Curated output: [`artifacts/studies/dqn_ablation/`](../artifacts/studies/dqn_ablation/)

Observed result:

- `DQN position-only`: success `0.67`, mean reward `4.46`
- `DQN reward-aware`: success `1.00`, mean reward `10.77`
- `DQN + Double`, `DQN + Dueling`, and `DQN vanilla` all solve the task under the current budget
- `DQN + prioritized replay + n-step` also solves the task, but does not dominate the simpler variants on this benchmark

### Generalization and robustness

```bash
rl-gridworld benchmark --config configs/generalization_medium.yaml --output-root outputs/studies
```

This produces a normal benchmark summary plus `generalization_summary.json`, transfer plots, and per-environment tables.

Curated output: [`artifacts/studies/generalization_medium/`](../artifacts/studies/generalization_medium/)

Observed result:

- `q_learning` transfers cleanly to both `medium_stochastic` and the held-out `medium_holdout`
- `dqn` remains strong on `medium_stochastic` but drops sharply on `medium_holdout`
- `value_iteration` remains strong because the held-out layouts are still small and structured
- on-policy methods remain the weakest transfer baselines under the current budgets

## How to read the results

- Value Iteration is the oracle-style baseline for this environment because it has direct access to the transition model.
- Q-Learning is the main tabular learning baseline.
- DQN is the main deep value baseline and uses replay, target-network updates, Double DQN targets, and a dueling head.
- REINFORCE is the highest-variance method in the suite and should be read as such.
- A2C is the lower-variance actor-critic baseline between REINFORCE and PPO.
- PPO is included as a stronger policy-gradient baseline, not as a claim of state-of-the-art benchmarking depth.
- The deep agents consume a reward-aware observation vector. That change is deliberate: the interactive environment is otherwise non-Markov once intermediate rewards are collected.
- On the reference preset, DQN is the only deep baseline that reliably closes the task. PPO is intermittent, and the lighter on-policy baselines are mainly useful as controlled failure cases.

## Why DQN works better here

- The environment is small, discrete, and stationary enough that value-based learning can exploit replay efficiently.
- The reward-aware observation fixes the partial observability that previously undermined deep agents after intermediate rewards were collected.
- Q-learning style methods benefit from dense reuse of rare successful transitions, while on-policy methods see those transitions only once per rollout.
- Sparse terminal rewards plus long horizons make credit assignment harder for REINFORCE, A2C, and PPO at the current budgets.

## Why the on-policy methods struggle

- They are more sample-hungry on this task than the value-based baselines.
- The benchmark uses honest, modest training budgets rather than heavily tuned PPO-friendly settings.
- Small environment size does not automatically favor policy-gradient methods when replay and bootstrapping are available.
- Failure traces tend to show looping or stalled navigation near intermediate reward cells rather than purposeful exploration toward the goal.
