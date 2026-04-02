from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class EnvironmentConfig:
    preset: str = "medium"
    stochastic: bool = False
    slip_prob: float = 0.1


@dataclass(slots=True)
class AnalysisConfig:
    plot_training_curves: bool = True
    plot_summary: bool = True
    plot_state_visits: bool = True
    plot_sample_efficiency: bool = True
    plot_generalization_summary: bool = True
    plot_failure_comparison: bool = True
    moving_average_window: int = 50
    bootstrap_samples: int = 1000
    ci_level: float = 0.95
    failure_trace_episodes: int = 8


@dataclass(slots=True)
class BenchmarkConfig:
    name: str
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    evaluation_episodes: int = 100
    seeds: list[int] = field(default_factory=lambda: [11, 29, 47])
    output_root: str = "outputs"
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    generalization_eval_configs: list[str] = field(default_factory=list)
    algorithms: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def config_from_dict(raw: dict[str, Any]) -> BenchmarkConfig:
    environment = EnvironmentConfig(**raw.get("environment", {}))
    analysis = AnalysisConfig(**raw.get("analysis", {}))
    return BenchmarkConfig(
        name=raw["name"],
        environment=environment,
        evaluation_episodes=raw.get("evaluation_episodes", 100),
        seeds=list(raw.get("seeds", [11, 29, 47])),
        output_root=raw.get("output_root", "outputs"),
        analysis=analysis,
        generalization_eval_configs=list(raw.get("generalization_eval_configs", [])),
        algorithms=raw.get("algorithms", {}),
    )


def load_config(path: str | Path) -> BenchmarkConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return config_from_dict(raw)


def resolve_config(path_or_name: str | None) -> tuple[Path, BenchmarkConfig]:
    if path_or_name is None:
        config_path = Path("configs/medium_deterministic.yaml")
    else:
        candidate = Path(path_or_name)
        if candidate.exists():
            config_path = candidate
        else:
            config_path = Path("configs") / f"{path_or_name}.yaml"
    return config_path, load_config(config_path)
