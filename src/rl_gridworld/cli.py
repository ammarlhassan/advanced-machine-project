from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import evaluate_run, run_benchmark, run_demo_episode, train_single
from .config import resolve_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GridWorld RL benchmark CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    benchmark_parser = subparsers.add_parser("benchmark", help="run the configured benchmark suite")
    benchmark_parser.add_argument("--config", default="configs/medium_deterministic.yaml")
    benchmark_parser.add_argument("--output-root")

    train_parser = subparsers.add_parser("train", help="train one algorithm from a config preset")
    train_parser.add_argument("--config", default="configs/medium_deterministic.yaml")
    train_parser.add_argument("--algorithm", required=True)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--output-root")

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate a saved single-run manifest")
    evaluate_parser.add_argument("--run-dir", required=True)
    evaluate_parser.add_argument("--episodes", type=int)
    evaluate_parser.add_argument("--seed", type=int)

    demo_parser = subparsers.add_parser("demo", help="run one saved policy for a single episode")
    demo_parser.add_argument("--run-dir", required=True)
    demo_parser.add_argument("--seed", type=int)
    demo_parser.add_argument("--max-steps", type=int)

    config_parser = subparsers.add_parser("show-config", help="print the resolved benchmark config")
    config_parser.add_argument("--config", default="configs/medium_deterministic.yaml")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "benchmark":
        benchmark_dir = run_benchmark(args.config, output_root=args.output_root)
        print(json.dumps({"benchmark_dir": str(benchmark_dir)}, indent=2))
        return
    if args.command == "train":
        run_dir = train_single(
            args.config,
            algorithm=args.algorithm,
            seed=args.seed,
            output_root=args.output_root,
        )
        print(json.dumps({"run_dir": str(run_dir)}, indent=2))
        return
    if args.command == "evaluate":
        metrics = evaluate_run(args.run_dir, episodes=args.episodes, seed=args.seed)
        print(json.dumps(metrics, indent=2))
        return
    if args.command == "demo":
        demo = run_demo_episode(args.run_dir, seed=args.seed, max_steps=args.max_steps)
        print(demo["final_grid"])
        print(
            json.dumps(
                {key: value for key, value in demo.items() if key != "final_grid"},
                indent=2,
            )
        )
        return
    if args.command == "show-config":
        config_path, config = resolve_config(args.config)
        print(
            json.dumps(
                {"config_path": str(Path(config_path)), "config": config.to_dict()},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
