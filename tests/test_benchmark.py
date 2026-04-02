from __future__ import annotations

from pathlib import Path

from rl_gridworld.benchmark import run_benchmark
from rl_gridworld.utils import load_json


def test_benchmark_schema(tmp_path: Path) -> None:
    benchmark_dir = run_benchmark("configs/smoke.yaml", output_root=tmp_path)
    summary = load_json(benchmark_dir / "summary.json")
    assert summary["name"] == "smoke"
    assert "config_hash" in summary
    assert "runtime" in summary
    assert "algorithms" in summary
    assert "q_learning" in summary["algorithms"]
    assert "dqn" in summary["algorithms"]
    assert "a2c" in summary["algorithms"]
    assert "aggregate" in summary["algorithms"]["q_learning"]
    assert (benchmark_dir / "figures" / "benchmark_summary.png").exists()
    assert (benchmark_dir / "figures" / "sample_efficiency.png").exists()
    assert (benchmark_dir / "tables" / "aggregate_metrics.md").exists()
    assert (benchmark_dir / "tables" / "per_seed_metrics.csv").exists()


def test_generalization_benchmark_outputs(tmp_path: Path) -> None:
    benchmark_dir = run_benchmark("configs/generalization_smoke.yaml", output_root=tmp_path)
    generalization = load_json(benchmark_dir / "generalization_summary.json")
    failure_summary = load_json(benchmark_dir / "failure_summary.json")
    assert "evaluations" in generalization
    assert "small_stochastic" in generalization["evaluations"]
    assert "small_holdout" in generalization["evaluations"]
    assert "ppo" in failure_summary
    assert (benchmark_dir / "figures" / "generalization_summary.png").exists()
    assert (benchmark_dir / "figures" / "failure_state_visits.png").exists()


def test_ablation_alias_config_runs(tmp_path: Path) -> None:
    benchmark_dir = run_benchmark("configs/dqn_ablation_smoke.yaml", output_root=tmp_path)
    summary = load_json(benchmark_dir / "summary.json")
    assert "dqn_position_only" in summary["algorithms"]
    assert "dqn_prioritized_nstep" in summary["algorithms"]
    run_payload = summary["algorithms"]["dqn_prioritized_nstep"]["runs"][0]
    assert run_payload["agent_type"] == "dqn"
    assert run_payload["train_stats"]["n_step"] == 3
