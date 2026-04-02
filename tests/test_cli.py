from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    return env


def test_cli_train_evaluate_demo(tmp_path: Path) -> None:
    train = subprocess.run(
        [
            sys.executable,
            "-m",
            "rl_gridworld.cli",
            "train",
            "--config",
            "configs/smoke.yaml",
            "--algorithm",
            "q_learning",
            "--output-root",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_cli_env(),
    )
    run_dir = Path(json.loads(train.stdout)["run_dir"])
    assert run_dir.exists()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert "runtime" in manifest
    assert "config_hash" in manifest

    evaluate = subprocess.run(
        [
            sys.executable,
            "-m",
            "rl_gridworld.cli",
            "evaluate",
            "--run-dir",
            str(run_dir),
            "--episodes",
            "3",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_cli_env(),
    )
    assert "mean_reward" in json.loads(evaluate.stdout)

    demo = subprocess.run(
        [
            sys.executable,
            "-m",
            "rl_gridworld.cli",
            "demo",
            "--run-dir",
            str(run_dir),
            "--max-steps",
            "10",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_cli_env(),
    )
    assert "trajectory" in demo.stdout
