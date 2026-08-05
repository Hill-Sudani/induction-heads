from __future__ import annotations

import argparse
import json
from pathlib import Path

from induction_heads.experiment import (
    compare_architectures,
    make_config,
    run_ablation,
    run_all,
    run_ood,
    train,
    visualize,
)


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=250,
        help="initial repeated-sequence curriculum steps",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--artifact-dir", default="artifacts")


def _print_report(report: object) -> None:
    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="induction-heads",
        description="Train and causally test small transformer induction heads.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train one model")
    _add_training_arguments(train_parser)
    train_parser.add_argument("--layers", type=int, choices=(1, 2), default=2)
    train_parser.add_argument("--run-name", default=None)

    all_parser = subparsers.add_parser(
        "run-all", help="run both models and every analysis"
    )
    _add_training_arguments(all_parser)

    visualize_parser = subparsers.add_parser(
        "visualize", help="score and plot every attention head"
    )
    visualize_parser.add_argument("--checkpoint", required=True)
    visualize_parser.add_argument("--artifact-dir", default="artifacts")
    visualize_parser.add_argument("--device", default="auto")

    ablate_parser = subparsers.add_parser(
        "ablate", help="run induction and control-head zero ablations"
    )
    ablate_parser.add_argument("--checkpoint", required=True)
    ablate_parser.add_argument("--artifact-dir", default="artifacts")
    ablate_parser.add_argument("--device", default="auto")

    ood_parser = subparsers.add_parser(
        "ood", help="evaluate on disjoint, unseen token IDs"
    )
    ood_parser.add_argument("--checkpoint", required=True)
    ood_parser.add_argument("--artifact-dir", default="artifacts")
    ood_parser.add_argument("--device", default="auto")

    compare_parser = subparsers.add_parser(
        "compare", help="compare trained one- and two-layer checkpoints"
    )
    compare_parser.add_argument("--one-layer", required=True)
    compare_parser.add_argument("--two-layer", required=True)
    compare_parser.add_argument("--artifact-dir", default="artifacts")
    compare_parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command in {"train", "run-all"}:
        layers = args.layers if args.command == "train" else 2
        run_name = (
            args.run_name
            if args.command == "train" and args.run_name
            else f"{layers}_layer"
        )
        config = make_config(
            layers=layers,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            eval_batches=args.eval_batches,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            seed=args.seed,
            device=args.device,
            artifact_dir=args.artifact_dir,
            run_name=run_name,
        )
        if args.command == "train":
            _, report = train(config)
        else:
            report = run_all(config)
        _print_report(report)
        return

    checkpoint = Path(args.checkpoint) if hasattr(args, "checkpoint") else None
    if args.command == "visualize":
        _print_report(
            visualize(
                checkpoint,
                artifact_dir=args.artifact_dir,
                device=args.device,
            )
        )
    elif args.command == "ablate":
        _print_report(
            run_ablation(
                checkpoint,
                artifact_dir=args.artifact_dir,
                device=args.device,
            )
        )
    elif args.command == "ood":
        _print_report(
            run_ood(
                checkpoint,
                artifact_dir=args.artifact_dir,
                device=args.device,
            )
        )
    elif args.command == "compare":
        _print_report(
            compare_architectures(
                args.one_layer,
                args.two_layer,
                artifact_dir=args.artifact_dir,
                device=args.device,
            )
        )


if __name__ == "__main__":
    main()
