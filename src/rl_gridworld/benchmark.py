from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .agents import (
    A2CAgent,
    DQNAgent,
    PPOAgent,
    QLearningAgent,
    REINFORCEAgent,
    ValueIterationAgent,
)
from .analysis import (
    plot_benchmark_summary,
    plot_failure_visit_comparison,
    plot_generalization_summary,
    plot_sample_efficiency,
    plot_state_visits,
    plot_training_curves,
    write_summary_tables,
)
from .config import BenchmarkConfig, config_from_dict, load_config
from .env import create_gridworld, validate_environment
from .utils import (
    load_json,
    runtime_metadata,
    save_json,
    stable_hash,
    timestamp_slug,
    utc_timestamp,
)

MODEL_FILENAMES = {
    "a2c": "agent.pt",
    "dqn": "agent.pt",
    "value_iteration": "agent.json",
    "q_learning": "agent.json",
    "reinforce": "agent.pt",
    "ppo": "agent.pt",
}


def _environment_snapshot(config: BenchmarkConfig) -> dict[str, Any]:
    env = create_gridworld(
        preset=config.environment.preset,
        stochastic=config.environment.stochastic,
        slip_prob=config.environment.slip_prob,
    )
    return {
        "preset": config.environment.preset,
        "stochastic": config.environment.stochastic,
        "slip_prob": config.environment.slip_prob,
        "grid_size": env.grid_size,
        "start_pos": env.start_pos,
        "goal_pos": env.goal_pos,
        "walls": sorted(env.walls),
        "pits": list(env.pits),
        "reward_positions": env.reward_positions,
        "step_reward": env.step_reward,
        "goal_reward": env.goal_reward,
        "pit_reward": env.pit_reward,
        "max_steps": env.max_steps,
    }


def _build_env(config: BenchmarkConfig, seed: int | None = None):
    env = create_gridworld(
        preset=config.environment.preset,
        stochastic=config.environment.stochastic,
        slip_prob=config.environment.slip_prob,
        seed=seed,
    )
    validate_environment(env)
    return env


def _enabled_algorithms(config: BenchmarkConfig) -> dict[str, dict[str, Any]]:
    return {
        name: params
        for name, params in config.algorithms.items()
        if params.get("enabled", True)
    }


def _agent_type(name: str, params: dict[str, Any]) -> str:
    return str(params.get("agent", name))


def _algorithm_label(name: str, params: dict[str, Any]) -> str:
    return str(params.get("label", name.replace("_", " ")))


def _observation_mode(params: dict[str, Any]) -> str:
    return str(params.get("observation_mode", "reward_aware"))


def _resolve_related_config(base_path: Path, candidate: str) -> Path:
    explicit = Path(candidate)
    if explicit.is_absolute() or explicit.exists():
        return explicit
    sibling = base_path.parent / candidate
    if sibling.exists():
        return sibling
    config_dir_candidate = Path("configs") / candidate
    if config_dir_candidate.exists():
        return config_dir_candidate
    return sibling


def _build_agent(agent_type: str, params: dict[str, Any], env: Any, seed: int):
    train_only_keys = {
        "enabled",
        "agent",
        "label",
        "n_episodes",
        "max_steps",
        "rollout_length",
        "observation_mode",
    }
    kwargs = {key: value for key, value in params.items() if key not in train_only_keys}
    observation_mode = _observation_mode(params)
    if agent_type == "value_iteration":
        return ValueIterationAgent(
            env.get_state_space(),
            env.get_action_space(),
            env.get_transition_model(),
            **kwargs,
        )
    if agent_type == "q_learning":
        return QLearningAgent(env.get_state_space(), env.get_action_space(), seed=seed, **kwargs)
    if agent_type == "dqn":
        return DQNAgent(
            env.get_state_space(),
            env.get_action_space(),
            observation_size=env.get_observation_size(mode=observation_mode),
            observation_mode=observation_mode,
            seed=seed,
            **kwargs,
        )
    if agent_type == "reinforce":
        return REINFORCEAgent(
            env.get_state_space(),
            env.get_action_space(),
            observation_size=env.get_observation_size(mode=observation_mode),
            observation_mode=observation_mode,
            seed=seed,
            **kwargs,
        )
    if agent_type == "a2c":
        return A2CAgent(
            env.get_state_space(),
            env.get_action_space(),
            observation_size=env.get_observation_size(mode=observation_mode),
            observation_mode=observation_mode,
            seed=seed,
            **kwargs,
        )
    if agent_type == "ppo":
        return PPOAgent(
            env.get_state_space(),
            env.get_action_space(),
            observation_size=env.get_observation_size(mode=observation_mode),
            observation_mode=observation_mode,
            seed=seed,
            **kwargs,
        )
    raise KeyError(f"unsupported algorithm: {agent_type}")


def _train_agent(agent_type: str, agent: Any, params: dict[str, Any], env: Any) -> dict[str, Any]:
    kwargs = {
        key: value
        for key, value in params.items()
        if key not in {"enabled", "agent", "label"}
    }
    if agent_type == "value_iteration":
        return agent.train(verbose=False)
    if agent_type in {"q_learning", "dqn", "reinforce", "a2c"}:
        return agent.train(
            env,
            n_episodes=kwargs.get("n_episodes", 1000),
            max_steps=kwargs.get("max_steps", env.max_steps),
            verbose=False,
        )
    if agent_type == "ppo":
        return agent.train(
            env,
            n_episodes=kwargs.get("n_episodes", 1000),
            max_steps=kwargs.get("max_steps", env.max_steps),
            rollout_length=kwargs.get("rollout_length", 128),
            verbose=False,
        )
    raise KeyError(agent_type)


def _run_payload(
    agent_type: str,
    agent: Any,
    train_stats: dict[str, Any],
    eval_stats: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "train_stats": train_stats,
        "eval_stats": eval_stats,
        "policy": agent.get_policy(),
        "value_function": agent.get_value_function(),
    }
    if agent_type == "value_iteration":
        payload["delta_history"] = agent.delta_history
    elif agent_type == "q_learning":
        payload["episode_rewards"] = agent.episode_rewards
        payload["episode_lengths"] = agent.episode_lengths
        payload["epsilon_history"] = agent.epsilon_history
        payload["td_errors"] = agent.td_errors
        payload["state_visits"] = agent.state_visits
    elif agent_type == "dqn":
        payload["episode_rewards"] = agent.episode_rewards
        payload["episode_lengths"] = agent.episode_lengths
        payload["loss_history"] = agent.loss_history
        payload["epsilon_history"] = agent.epsilon_history
        payload["state_visits"] = agent.state_visits
        payload["mean_q_history"] = agent.mean_q_history
    elif agent_type == "reinforce":
        payload["episode_rewards"] = agent.episode_rewards
        payload["episode_lengths"] = agent.episode_lengths
        payload["policy_losses"] = agent.policy_losses
        payload["baseline_losses"] = agent.baseline_losses
        payload["entropy_history"] = agent.entropy_history
        payload["state_visits"] = agent.state_visits
    elif agent_type == "a2c":
        payload["episode_rewards"] = agent.episode_rewards
        payload["episode_lengths"] = agent.episode_lengths
        payload["policy_losses"] = agent.policy_losses
        payload["value_losses"] = agent.value_losses
        payload["entropy_history"] = agent.entropy_history
        payload["state_visits"] = agent.state_visits
    elif agent_type == "ppo":
        payload["episode_rewards"] = agent.episode_rewards
        payload["episode_lengths"] = agent.episode_lengths
        payload["policy_losses"] = agent.policy_losses
        payload["value_losses"] = agent.value_losses
        payload["entropy_history"] = agent.entropy_history
        payload["clip_fractions"] = agent.clip_fractions
        payload["approx_kl_history"] = agent.approx_kl_history
        payload["state_visits"] = agent.state_visits
    return payload


def _bootstrap_ci(
    values: list[float],
    *,
    samples: int,
    ci_level: float,
) -> dict[str, float]:
    if not values:
        return {"low": 0.0, "high": 0.0}
    if len(values) == 1:
        return {"low": float(values[0]), "high": float(values[0])}
    rng = np.random.default_rng(0)
    array = np.asarray(values, dtype=np.float64)
    boot = []
    for _ in range(samples):
        sample = rng.choice(array, size=len(array), replace=True)
        boot.append(float(sample.mean()))
    alpha = (1.0 - ci_level) / 2.0
    return {
        "low": float(np.quantile(boot, alpha)),
        "high": float(np.quantile(boot, 1.0 - alpha)),
    }


def _per_seed_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        rows.append(
            {
                "seed": run["seed"],
                "mean_reward": run["eval_stats"]["mean_reward"],
                "success_rate": run["eval_stats"]["success_rate"],
                "mean_length": run["eval_stats"]["mean_length"],
                "training_time": run["train_stats"]["total_time"],
            }
        )
    return rows


def _summarize_runs(
    runs: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    ci_level: float,
) -> dict[str, Any]:
    rewards = [run["eval_stats"]["mean_reward"] for run in runs]
    success_rates = [run["eval_stats"]["success_rate"] for run in runs]
    episode_lengths = [run["eval_stats"]["mean_length"] for run in runs]
    train_times = [run["train_stats"]["total_time"] for run in runs]
    reward_mean = float(np.mean(rewards))
    success_rate_mean = float(np.mean(success_rates))
    mean_length_mean = float(np.mean(episode_lengths))
    training_time_mean = float(np.mean(train_times))
    return {
        "n_runs": len(runs),
        "mean_reward_mean": reward_mean,
        "mean_reward_std": float(np.std(rewards)),
        "mean_reward_ci": _bootstrap_ci(
            rewards,
            samples=bootstrap_samples,
            ci_level=ci_level,
        ),
        "success_rate_mean": success_rate_mean,
        "success_rate_std": float(np.std(success_rates)),
        "success_rate_ci": _bootstrap_ci(
            success_rates,
            samples=bootstrap_samples,
            ci_level=ci_level,
        ),
        "mean_length_mean": mean_length_mean,
        "mean_length_std": float(np.std(episode_lengths)),
        "mean_length_ci": _bootstrap_ci(
            episode_lengths,
            samples=bootstrap_samples,
            ci_level=ci_level,
        ),
        "training_time_mean": training_time_mean,
        "training_time_std": float(np.std(train_times)),
        "training_time_ci": _bootstrap_ci(
            train_times,
            samples=bootstrap_samples,
            ci_level=ci_level,
        ),
    }


def _policy_action(agent_type: str, agent: Any, state: int, observation: np.ndarray) -> int:
    if agent_type == "value_iteration":
        return int(agent.get_action(state))
    if agent_type == "q_learning":
        return int(agent.get_action(state, training=False))
    action = agent.get_action(observation, training=False)
    if isinstance(action, tuple):
        return int(action[0])
    return int(action)


def _loop_metrics(states: list[int]) -> dict[str, Any]:
    counts = Counter(states)
    unique_states = len(counts)
    revisit_ratio = 0.0 if not states else 1.0 - (unique_states / len(states))
    oscillation_count = sum(
        1
        for index in range(2, len(states))
        if states[index] == states[index - 2] and states[index] != states[index - 1]
    )
    return {
        "unique_states": unique_states,
        "revisit_ratio": revisit_ratio,
        "oscillation_count": oscillation_count,
        "top_revisited_states": counts.most_common(5),
    }


def _rollout_episode(
    agent_type: str,
    agent: Any,
    env: Any,
    *,
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    observation_mode = getattr(agent, "observation_mode", "reward_aware")
    state, _ = env.reset(seed=seed)
    observation = env.observe(mode=observation_mode)
    states = [state]
    total_reward = 0.0
    transitions: list[dict[str, Any]] = []
    terminated = False
    truncated = False

    for step_idx in range(max_steps):
        action = _policy_action(agent_type, agent, state, observation)
        next_state, reward, terminated, truncated, info = env.step(action)
        next_observation = env.observe(mode=observation_mode)
        total_reward += reward
        transitions.append(
            {
                "step": step_idx + 1,
                "state": state,
                "action": action,
                "next_state": next_state,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "pos": info["pos"],
            }
        )
        state = next_state
        observation = next_observation
        states.append(state)
        if terminated or truncated:
            break

    success = bool(terminated and transitions and transitions[-1]["reward"] > 0)
    return {
        "seed": seed,
        "total_reward": total_reward,
        "steps": len(transitions),
        "success": success,
        "terminated": terminated,
        "truncated": truncated,
        "trajectory": env.trajectory,
        "states": states,
        "transitions": transitions,
        "loop_metrics": _loop_metrics(states),
        "final_grid": env.render(mode="ansi"),
    }


def _representative_failure_trace(
    agent_type: str,
    agent: Any,
    env: Any,
    *,
    seed: int,
    max_steps: int,
    episodes: int,
) -> dict[str, Any] | None:
    best_trace: dict[str, Any] | None = None
    for offset in range(episodes):
        trace = _rollout_episode(
            agent_type,
            agent,
            env,
            seed=seed + offset,
            max_steps=max_steps,
        )
        if trace["success"]:
            continue
        if best_trace is None:
            best_trace = trace
            continue
        current_score = (
            trace["loop_metrics"]["revisit_ratio"],
            trace["steps"],
        )
        best_score = (
            best_trace["loop_metrics"]["revisit_ratio"],
            best_trace["steps"],
        )
        if current_score > best_score:
            best_trace = trace
    return best_trace


def _evaluate_generalization(
    agent_type: str,
    agent: Any,
    seed: int,
    params: dict[str, Any],
    generalization_configs: list[tuple[Path, BenchmarkConfig]],
) -> dict[str, Any]:
    if not generalization_configs:
        return {}
    evaluations: dict[str, Any] = {}
    for eval_path, eval_config in generalization_configs:
        eval_env = _build_env(eval_config, seed)
        eval_stats = agent.evaluate_policy(
            eval_env,
            n_episodes=eval_config.evaluation_episodes,
            max_steps=params.get("max_steps", eval_env.max_steps),
            seed=seed,
        )
        evaluations[eval_config.name] = {
            "config_path": str(eval_path),
            "environment": _environment_snapshot(eval_config),
            "eval_stats": eval_stats,
            "agent_type": agent_type,
        }
    return evaluations


def _save_single_run(
    config: BenchmarkConfig,
    name: str,
    params: dict[str, Any],
    seed: int,
    output_dir: Path,
    *,
    generalization_configs: list[tuple[Path, BenchmarkConfig]] | None = None,
) -> tuple[dict[str, Any], Path]:
    agent_type = _agent_type(name, params)
    label = _algorithm_label(name, params)
    env = _build_env(config, seed)
    agent = _build_agent(agent_type, params, env, seed)
    train_stats = _train_agent(agent_type, agent, params, env)
    eval_stats = agent.evaluate_policy(
        env,
        n_episodes=config.evaluation_episodes,
        max_steps=params.get("max_steps", env.max_steps),
        seed=seed,
    )
    run_payload = _run_payload(agent_type, agent, train_stats, eval_stats)
    run_payload["algorithm"] = name
    run_payload["agent_type"] = agent_type
    run_payload["label"] = label

    representative_failure = _representative_failure_trace(
        agent_type,
        agent,
        env,
        seed=seed,
        max_steps=params.get("max_steps", env.max_steps),
        episodes=config.analysis.failure_trace_episodes,
    )
    if representative_failure is not None:
        run_payload["representative_failure"] = representative_failure

    generalization = _evaluate_generalization(
        agent_type,
        agent,
        seed,
        params,
        generalization_configs or [],
    )
    if generalization:
        run_payload["generalization"] = generalization

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILENAMES[agent_type]
    metrics_path = output_dir / "metrics.json"
    manifest_path = output_dir / "manifest.json"

    agent.save(model_path)
    save_json(run_payload, metrics_path)
    manifest = {
        "algorithm": name,
        "agent_type": agent_type,
        "label": label,
        "seed": seed,
        "created_at": utc_timestamp(),
        "config": config.to_dict(),
        "config_hash": stable_hash(config.to_dict()),
        "environment": _environment_snapshot(config),
        "model_path": str(model_path.relative_to(output_dir)),
        "metrics_path": str(metrics_path.relative_to(output_dir)),
        "runtime": runtime_metadata(
            device=str(getattr(agent, "device", None)),
            cwd=Path.cwd(),
        ),
    }
    save_json(manifest, manifest_path)
    run_payload["seed"] = seed
    run_payload["manifest_path"] = str(manifest_path.relative_to(output_dir))
    return run_payload, output_dir


def train_single(
    config_path: str | Path,
    *,
    algorithm: str,
    seed: int | None = None,
    output_root: str | Path | None = None,
) -> Path:
    config = load_config(config_path)
    if algorithm not in _enabled_algorithms(config):
        raise KeyError(f"{algorithm} is not enabled in {config_path}")
    seed = config.seeds[0] if seed is None else seed
    root = Path(output_root or config.output_root)
    run_dir = root / "single_runs" / f"{algorithm}_{config.name}_{seed}_{timestamp_slug()}"
    _save_single_run(config, algorithm, config.algorithms[algorithm], seed, run_dir)
    return run_dir


def _load_agent_from_manifest(manifest: dict[str, Any], run_dir: Path):
    config = config_from_dict(manifest["config"])
    env = _build_env(config, manifest["seed"])
    params = config.algorithms[manifest["algorithm"]]
    agent = _build_agent(
        manifest.get("agent_type", manifest["algorithm"]),
        params,
        env,
        manifest["seed"],
    )
    agent.load(run_dir / manifest["model_path"])
    return config, env, agent


def evaluate_run(
    run_dir: str | Path,
    *,
    episodes: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    manifest = load_json(run_path / "manifest.json")
    config, env, agent = _load_agent_from_manifest(manifest, run_path)
    evaluation = agent.evaluate_policy(
        env,
        n_episodes=episodes or config.evaluation_episodes,
        seed=seed or manifest["seed"],
    )
    save_json(
        {"evaluation": evaluation, "evaluated_at": utc_timestamp()},
        run_path / "evaluation.json",
    )
    return evaluation


def run_demo_episode(
    run_dir: str | Path,
    *,
    seed: int | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    manifest = load_json(run_path / "manifest.json")
    config, env, agent = _load_agent_from_manifest(manifest, run_path)
    agent_type = manifest.get("agent_type", manifest["algorithm"])
    trace = _rollout_episode(
        agent_type,
        agent,
        env,
        seed=seed or manifest["seed"],
        max_steps=max_steps or env.max_steps,
    )
    return {
        "algorithm": manifest["algorithm"],
        "agent_type": agent_type,
        "total_reward": trace["total_reward"],
        "steps": trace["steps"],
        "terminated": trace["terminated"],
        "truncated": trace["truncated"],
        "trajectory": trace["trajectory"],
        "loop_metrics": trace["loop_metrics"],
        "final_grid": trace["final_grid"],
    }


def _summarize_generalization(
    summary: dict[str, Any],
    *,
    bootstrap_samples: int,
    ci_level: float,
) -> dict[str, Any]:
    generalization_summary = {
        "train_environment": summary["environment"],
        "evaluations": {},
    }
    algorithms = summary["algorithms"]
    if not algorithms:
        return generalization_summary

    first_algorithm = next(iter(algorithms.values()))
    first_run = first_algorithm["runs"][0] if first_algorithm["runs"] else {}
    eval_names = list(first_run.get("generalization", {}).keys())
    for eval_name in eval_names:
        environment = first_run["generalization"][eval_name]["environment"]
        config_path = first_run["generalization"][eval_name]["config_path"]
        generalization_summary["evaluations"][eval_name] = {
            "config_path": config_path,
            "environment": environment,
            "algorithms": {},
        }
        for algorithm_name, payload in algorithms.items():
            eval_runs = []
            for run in payload["runs"]:
                eval_runs.append(
                    {
                        "seed": run["seed"],
                        "train_stats": run["train_stats"],
                        "eval_stats": run["generalization"][eval_name]["eval_stats"],
                    }
                )
            generalization_summary["evaluations"][eval_name]["algorithms"][algorithm_name] = {
                "label": payload["label"],
                "agent_type": payload["agent_type"],
                "aggregate": _summarize_runs(
                    eval_runs,
                    bootstrap_samples=bootstrap_samples,
                    ci_level=ci_level,
                ),
                "per_seed": _per_seed_rows(eval_runs),
            }
    return generalization_summary


def _failure_summary(summary: dict[str, Any]) -> dict[str, Any]:
    failure_summary: dict[str, Any] = {}
    for name, payload in summary["algorithms"].items():
        representative_failures = [
            run["representative_failure"]
            for run in payload["runs"]
            if run.get("representative_failure") is not None
        ]
        representative = None
        mean_revisit_ratio = 0.0
        if representative_failures:
            representative = max(
                representative_failures,
                key=lambda item: (
                    item["loop_metrics"]["revisit_ratio"],
                    item["steps"],
                ),
            )
            mean_revisit_ratio = float(
                np.mean([item["loop_metrics"]["revisit_ratio"] for item in representative_failures])
            )
        failure_summary[name] = {
            "label": payload["label"],
            "agent_type": payload["agent_type"],
            "failure_rate": 1.0 - payload["aggregate"]["success_rate_mean"],
            "mean_reward": payload["aggregate"]["mean_reward_mean"],
            "mean_length": payload["aggregate"]["mean_length_mean"],
            "mean_revisit_ratio": mean_revisit_ratio,
            "representative_failure": representative,
        }
    return failure_summary


def run_benchmark(config_path: str | Path, *, output_root: str | Path | None = None) -> Path:
    config_path = Path(config_path)
    config = load_config(config_path)
    output_base = Path(output_root or config.output_root)
    benchmark_dir = output_base / f"{config.name}_{timestamp_slug()}"
    figures_dir = benchmark_dir / "figures"
    runs_dir = benchmark_dir / "runs"
    traces_dir = benchmark_dir / "failure_traces"

    generalization_configs = []
    for candidate in config.generalization_eval_configs:
        resolved = _resolve_related_config(config_path, candidate)
        generalization_configs.append((resolved, load_config(resolved)))

    summary = {
        "name": config.name,
        "created_at": utc_timestamp(),
        "config_path": str(config_path),
        "config_hash": stable_hash(config.to_dict()),
        "config": config.to_dict(),
        "environment": _environment_snapshot(config),
        "runtime": runtime_metadata(cwd=Path.cwd()),
        "algorithms": {},
    }

    enabled = _enabled_algorithms(config)
    for name, params in enabled.items():
        algorithm_runs: list[dict[str, Any]] = []
        for seed in config.seeds:
            run_payload, _ = _save_single_run(
                config,
                name,
                params,
                seed,
                runs_dir / name / f"seed_{seed}",
                generalization_configs=generalization_configs,
            )
            algorithm_runs.append(run_payload)
        summary["algorithms"][name] = {
            "label": _algorithm_label(name, params),
            "agent_type": _agent_type(name, params),
            "aggregate": _summarize_runs(
                algorithm_runs,
                bootstrap_samples=config.analysis.bootstrap_samples,
                ci_level=config.analysis.ci_level,
            ),
            "per_seed": _per_seed_rows(algorithm_runs),
            "runs": algorithm_runs,
        }

    save_json(summary, benchmark_dir / "summary.json")
    failure_summary = _failure_summary(summary)
    save_json(failure_summary, benchmark_dir / "failure_summary.json")

    for name, payload in failure_summary.items():
        representative = payload.get("representative_failure")
        if representative is None:
            continue
        save_json(representative, traces_dir / f"{name}.json")

    generalization_summary = {}
    if generalization_configs:
        generalization_summary = _summarize_generalization(
            summary,
            bootstrap_samples=config.analysis.bootstrap_samples,
            ci_level=config.analysis.ci_level,
        )
        save_json(generalization_summary, benchmark_dir / "generalization_summary.json")

    write_summary_tables(
        summary,
        benchmark_dir / "tables",
        generalization_summary=generalization_summary,
    )

    if config.analysis.plot_training_curves:
        plot_training_curves(
            summary,
            figures_dir / "training_curves.png",
            window=config.analysis.moving_average_window,
        )
    if config.analysis.plot_sample_efficiency:
        plot_sample_efficiency(
            summary,
            figures_dir / "sample_efficiency.png",
            window=config.analysis.moving_average_window,
        )
    if config.analysis.plot_summary:
        plot_benchmark_summary(summary, figures_dir / "benchmark_summary.png")
    if config.analysis.plot_generalization_summary and generalization_summary:
        plot_generalization_summary(
            summary,
            generalization_summary,
            figures_dir / "generalization_summary.png",
        )
    if config.analysis.plot_state_visits:
        for algorithm_name, payload in summary["algorithms"].items():
            first_run = payload["runs"][0]
            if "state_visits" not in first_run:
                continue
            plot_state_visits(
                first_run,
                tuple(summary["environment"]["grid_size"]),
                figures_dir / f"{algorithm_name}_state_visits.png",
            )
    if config.analysis.plot_failure_comparison:
        failure_algorithms = [
            name
            for name, payload in failure_summary.items()
            if payload["failure_rate"] > 0.0
        ]
        if failure_algorithms:
            plot_failure_visit_comparison(
                summary,
                failure_algorithms,
                figures_dir / "failure_state_visits.png",
            )
    return benchmark_dir
