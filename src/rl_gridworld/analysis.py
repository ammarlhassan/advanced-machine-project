from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _display_name(summary: dict[str, Any], algorithm_name: str) -> str:
    payload = summary["algorithms"][algorithm_name]
    return payload.get("label", algorithm_name.replace("_", " "))


def _stack_series(runs: list[dict[str, Any]], key: str) -> np.ndarray | None:
    series = []
    for run in runs:
        values = run.get(key)
        if values is None:
            continue
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0:
            continue
        series.append(array)
    if not series:
        return None
    min_length = min(len(item) for item in series)
    if min_length == 0:
        return None
    aligned = [item[:min_length] for item in series]
    return np.vstack(aligned)


def _moving_average(series: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    if len(series) < window:
        return np.arange(1, len(series) + 1), series
    kernel = np.ones(window) / window
    smoothed = np.convolve(series, kernel, mode="valid")
    x_axis = np.arange(window, window + len(smoothed))
    return x_axis, smoothed


def plot_training_curves(summary: dict[str, Any], output_path: Path, window: int = 50) -> None:
    algorithms = summary["algorithms"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    reward_ax, convergence_ax = axes
    for name, payload in algorithms.items():
        stacked = _stack_series(payload["runs"], "episode_rewards")
        if stacked is None:
            continue
        mean_series = stacked.mean(axis=0)
        x_axis, smooth_series = _moving_average(mean_series, window)
        reward_ax.plot(x_axis, smooth_series, linewidth=2, label=_display_name(summary, name))

    value_iteration_runs = algorithms.get("value_iteration", {}).get("runs", [])
    stacked_delta = _stack_series(value_iteration_runs, "delta_history")
    if stacked_delta is not None:
        convergence_ax.semilogy(
            np.arange(1, stacked_delta.shape[1] + 1),
            stacked_delta.mean(axis=0),
            linewidth=2,
        )

    reward_ax.set_title("Learning curves")
    reward_ax.set_xlabel("Episode")
    reward_ax.set_ylabel("Episode reward")
    reward_ax.grid(alpha=0.3)
    reward_ax.legend()

    convergence_ax.set_title("Value iteration convergence")
    convergence_ax.set_xlabel("Iteration")
    convergence_ax.set_ylabel("Delta")
    convergence_ax.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sample_efficiency(summary: dict[str, Any], output_path: Path, window: int = 50) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, payload in summary["algorithms"].items():
        stacked = _stack_series(payload["runs"], "episode_rewards")
        if stacked is None:
            continue
        x_axis, mean_series = _moving_average(stacked.mean(axis=0), window)
        if stacked.shape[0] > 1 and stacked.shape[1] >= window:
            aligned = []
            for row in stacked:
                _, smooth = _moving_average(row, window)
                aligned.append(smooth)
            stacked_smooth = np.vstack(aligned)
            std_series = stacked_smooth.std(axis=0)
            ci = 1.96 * std_series / np.sqrt(stacked_smooth.shape[0])
            ax.fill_between(x_axis, mean_series - ci, mean_series + ci, alpha=0.15)
        ax.plot(x_axis, mean_series, linewidth=2, label=_display_name(summary, name))

    ax.set_title("Sample efficiency")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode reward")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_summary(summary: dict[str, Any], output_path: Path) -> None:
    algorithms = list(summary["algorithms"].keys())
    labels = [_display_name(summary, name) for name in algorithms]
    rewards = [summary["algorithms"][name]["aggregate"]["mean_reward_mean"] for name in algorithms]
    reward_errors = [
        [
            summary["algorithms"][name]["aggregate"]["mean_reward_mean"]
            - summary["algorithms"][name]["aggregate"]["mean_reward_ci"]["low"],
            summary["algorithms"][name]["aggregate"]["mean_reward_ci"]["high"]
            - summary["algorithms"][name]["aggregate"]["mean_reward_mean"],
        ]
        for name in algorithms
    ]
    success_rates = [
        summary["algorithms"][name]["aggregate"]["success_rate_mean"] for name in algorithms
    ]
    success_errors = [
        [
            summary["algorithms"][name]["aggregate"]["success_rate_mean"]
            - summary["algorithms"][name]["aggregate"]["success_rate_ci"]["low"],
            summary["algorithms"][name]["aggregate"]["success_rate_ci"]["high"]
            - summary["algorithms"][name]["aggregate"]["success_rate_mean"],
        ]
        for name in algorithms
    ]
    train_times = [
        summary["algorithms"][name]["aggregate"]["training_time_mean"] for name in algorithms
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [
        ("Mean reward", rewards, np.asarray(reward_errors).T),
        ("Success rate", success_rates, np.asarray(success_errors).T),
        ("Training time (s)", train_times, None),
    ]
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(algorithms), 3)))
    for axis, (title, values, errors) in zip(axes, metrics, strict=True):
        axis.bar(
            labels,
            values,
            color=colors[: len(algorithms)],
            yerr=errors,
            capsize=4 if errors is not None else 0,
        )
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_generalization_summary(
    summary: dict[str, Any],
    generalization_summary: dict[str, Any],
    output_path: Path,
) -> None:
    eval_names = ["train"] + list(generalization_summary.get("evaluations", {}).keys())
    algorithms = list(summary["algorithms"].keys())
    labels = [_display_name(summary, name) for name in algorithms]
    x_positions = np.arange(len(eval_names))
    width = 0.8 / max(len(algorithms), 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(algorithms), 3)))
    for index, algorithm_name in enumerate(algorithms):
        values = [summary["algorithms"][algorithm_name]["aggregate"]["success_rate_mean"]]
        for eval_name in generalization_summary.get("evaluations", {}):
            values.append(
                generalization_summary["evaluations"][eval_name]["algorithms"][algorithm_name][
                    "aggregate"
                ]["success_rate_mean"]
            )
        ax.bar(
            x_positions + (index - (len(algorithms) - 1) / 2.0) * width,
            values,
            width=width,
            label=labels[index],
            color=colors[index],
        )

    ax.set_title("Generalization success rates")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(eval_names, rotation=20)
    ax.set_ylabel("Success rate")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncols=2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_state_visits(
    run_metrics: dict[str, Any],
    grid_shape: tuple[int, int],
    output_path: Path,
) -> None:
    state_visits = run_metrics.get("state_visits")
    if state_visits is None or len(state_visits) == 0:
        return
    values = np.asarray(state_visits, dtype=np.float64).reshape(grid_shape)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(values, cmap="magma")
    ax.set_title("State visitation")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_failure_visit_comparison(
    summary: dict[str, Any],
    algorithm_names: list[str],
    output_path: Path,
) -> None:
    if not algorithm_names:
        return
    grid_shape = tuple(summary["environment"]["grid_size"])
    fig, axes = plt.subplots(1, len(algorithm_names), figsize=(5 * len(algorithm_names), 4))
    if len(algorithm_names) == 1:
        axes = [axes]
    for axis, algorithm_name in zip(axes, algorithm_names, strict=True):
        runs = summary["algorithms"][algorithm_name]["runs"]
        stacked = _stack_series(runs, "state_visits")
        if stacked is None:
            axis.axis("off")
            continue
        values = stacked.mean(axis=0).reshape(grid_shape)
        image = axis.imshow(values, cmap="magma")
        axis.set_title(_display_name(summary, algorithm_name))
        axis.set_xlabel("Column")
        axis.set_ylabel("Row")
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.suptitle("Failure-mode state visitation", y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary_tables(
    summary: dict[str, Any],
    output_dir: Path,
    *,
    generalization_summary: dict[str, Any] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregate_lines = [
        (
            "| Algorithm | Mean Reward | Reward CI | Success Rate | Success CI | "
            "Mean Length | Training Time (s) |"
        ),
        "| --- | ---: | --- | ---: | --- | ---: | ---: |",
    ]
    per_seed_rows: list[dict[str, Any]] = []
    for algorithm_name, payload in summary["algorithms"].items():
        aggregate = payload["aggregate"]
        aggregate_lines.append(
            "| "
            + " | ".join(
                        [
                            payload.get("label", algorithm_name),
                            f"{aggregate['mean_reward_mean']:.2f}",
                            (
                                f"[{aggregate['mean_reward_ci']['low']:.2f}, "
                                f"{aggregate['mean_reward_ci']['high']:.2f}]"
                            ),
                            f"{aggregate['success_rate_mean']:.2f}",
                            (
                                f"[{aggregate['success_rate_ci']['low']:.2f}, "
                                f"{aggregate['success_rate_ci']['high']:.2f}]"
                            ),
                            f"{aggregate['mean_length_mean']:.2f}",
                            f"{aggregate['training_time_mean']:.2f}",
                        ]
            )
            + " |"
        )
        for row in payload["per_seed"]:
            per_seed_rows.append(
                {
                    "algorithm": payload.get("label", algorithm_name),
                    **row,
                }
            )

    (output_dir / "aggregate_metrics.md").write_text(
        "\n".join(aggregate_lines) + "\n",
        encoding="utf-8",
    )

    with (output_dir / "per_seed_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "algorithm",
                "seed",
                "mean_reward",
                "success_rate",
                "mean_length",
                "training_time",
            ],
        )
        writer.writeheader()
        for row in per_seed_rows:
            writer.writerow(row)

    if not generalization_summary:
        return

    generalization_lines = [
        "| Evaluation Env | Algorithm | Mean Reward | Success Rate | Mean Length |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for eval_name, payload in generalization_summary.get("evaluations", {}).items():
        for algorithm_name, algorithm_payload in payload["algorithms"].items():
            aggregate = algorithm_payload["aggregate"]
            generalization_lines.append(
                "| "
                + " | ".join(
                    [
                        eval_name,
                        algorithm_payload.get("label", algorithm_name),
                        f"{aggregate['mean_reward_mean']:.2f}",
                        f"{aggregate['success_rate_mean']:.2f}",
                        f"{aggregate['mean_length_mean']:.2f}",
                    ]
                )
                + " |"
            )

    (output_dir / "generalization_metrics.md").write_text(
        "\n".join(generalization_lines) + "\n",
        encoding="utf-8",
    )
