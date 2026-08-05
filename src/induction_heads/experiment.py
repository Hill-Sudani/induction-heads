from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from induction_heads.config import ExperimentConfig, ModelConfig
from induction_heads.data import (
    Split,
    TaskBatch,
    TaskKind,
    allowed_output_mask,
    generate_batch,
)
from induction_heads.metrics import (
    detect_phase_change,
    induction_scores,
    masked_loss_and_accuracy,
    previous_token_scores,
)
from induction_heads.model import InductionTransformer
from induction_heads.plots import (
    plot_ablation_results,
    plot_all_head_attention,
    plot_architecture_comparison,
    plot_head_scores,
    plot_training_history,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
    return device


def _artifact_paths(config: ExperimentConfig) -> dict[str, Path]:
    root = config.artifacts
    return {
        "checkpoint": root / "checkpoints" / f"{config.run_name}.pt",
        "history": root / "metrics" / f"{config.run_name}_history.json",
        "phase": root / "metrics" / f"{config.run_name}_phase_change.json",
        "training_plot": root / "plots" / f"{config.run_name}_training.png",
    }


def _json_dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def evaluate(
    model: InductionTransformer,
    config: ExperimentConfig,
    *,
    split: Split,
    n_batches: int | None = None,
    batch_size: int | None = None,
    ablations: Mapping[int, Sequence[int]] | None = None,
    seed_offset: int = 10_000,
    collect_attention_scores: bool = True,
    task_kind: TaskKind = "associative",
) -> dict[str, object]:
    model.eval()
    device = next(model.parameters()).device
    n_batches = n_batches or config.eval_batches
    batch_size = batch_size or config.batch_size
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed + seed_offset + (1 if split == "ood" else 0))
    allowed = allowed_output_mask(config.task, split, device=device)

    losses: list[float] = []
    accuracies: list[float] = []
    induction_total: torch.Tensor | None = None
    previous_total: torch.Tensor | None = None
    for _ in range(n_batches):
        batch = generate_batch(
            config.task,
            batch_size,
            split=split,
            task_kind=task_kind,
            generator=generator,
            device=device,
        )
        output = model(
            batch.inputs,
            ablations=ablations,
            return_attentions=collect_attention_scores,
        )
        loss, accuracy = masked_loss_and_accuracy(output.logits, batch, allowed)
        losses.append(float(loss))
        accuracies.append(float(accuracy))
        if output.attentions is not None:
            current_induction = induction_scores(output.attentions, batch)
            current_previous = previous_token_scores(output.attentions, batch)
            induction_total = (
                current_induction
                if induction_total is None
                else induction_total + current_induction
            )
            previous_total = (
                current_previous
                if previous_total is None
                else previous_total + current_previous
            )

    result: dict[str, object] = {
        "split": split,
        "loss": float(np.mean(losses)),
        "accuracy": float(np.mean(accuracies)),
        "n_examples": n_batches * batch_size,
    }
    if induction_total is not None and previous_total is not None:
        result["induction_scores"] = (induction_total / n_batches).cpu().tolist()
        result["previous_token_scores"] = (
            previous_total / n_batches
        ).cpu().tolist()
    return result


def train(config: ExperimentConfig) -> tuple[InductionTransformer, dict[str, object]]:
    config.validate()
    seed_everything(config.seed)
    device = resolve_device(config.device)
    model = InductionTransformer(
        config.task,
        config.model,
        initialization_seed=config.seed,
    ).to(device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
    )
    train_generator = torch.Generator(device="cpu")
    train_generator.manual_seed(config.seed + 1)
    allowed = allowed_output_mask(config.task, "train", device=device)
    history: list[dict[str, object]] = []
    interval_losses: list[float] = []
    started = time.perf_counter()

    def record_evaluation(step: int) -> dict[str, object]:
        validation = evaluate(
            model,
            config,
            split="train",
            seed_offset=20_000,
            task_kind="associative",
        )
        repeated_validation = evaluate(
            model,
            config,
            split="train",
            seed_offset=21_000,
            task_kind="repeated",
        )
        row: dict[str, object] = {
            "step": step,
            "training_loss": (
                float(np.mean(interval_losses)) if interval_losses else None
            ),
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "induction_scores": validation["induction_scores"],
            "previous_token_scores": validation["previous_token_scores"],
            "repeated_validation_loss": repeated_validation["loss"],
            "repeated_validation_accuracy": repeated_validation["accuracy"],
            "repeated_induction_scores": repeated_validation["induction_scores"],
        }
        history.append(row)
        print(
            f"step={step:5d} "
            f"train_loss={row['training_loss']!s:>8} "
            f"val_loss={float(validation['loss']):.4f} "
            f"val_acc={float(validation['accuracy']):.4f} "
            f"repeated_acc={float(repeated_validation['accuracy']):.4f} "
            f"best_induction="
            f"{max(max(layer) for layer in validation['induction_scores']):.4f}",
            flush=True,
        )
        return validation

    record_evaluation(0)
    for step in range(1, config.steps + 1):
        model.train()
        batch = generate_batch(
            config.task,
            config.batch_size,
            split="train",
            task_kind=(
                "repeated" if step <= config.warmup_steps else "associative"
            ),
            generator=train_generator,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        output = model(batch.inputs)
        loss, _ = masked_loss_and_accuracy(output.logits, batch, allowed)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        interval_losses.append(float(loss.detach()))

        if step % config.eval_interval == 0 or step == config.steps:
            record_evaluation(step)
            interval_losses.clear()

    elapsed = time.perf_counter() - started
    phase = {
        "repeated_warmup": detect_phase_change(
            history,
            accuracy_key="repeated_validation_accuracy",
            loss_key="repeated_validation_loss",
            start_step=0,
            end_step=config.warmup_steps,
        ),
        "associative_recall": detect_phase_change(
            history,
            start_step=config.warmup_steps + config.eval_interval,
        ),
        "criterion_frozen_after_calibration": True,
        "interpretation": (
            "These are operational abruptness diagnostics, not claims of a "
            "thermodynamic phase transition."
        ),
    }
    final_evaluation = evaluate(
        model,
        config,
        split="train",
        seed_offset=30_000,
        n_batches=max(config.eval_batches, 32),
        task_kind="associative",
    )
    paths = _artifact_paths(config)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "final_evaluation": final_evaluation,
            "phase_change": phase,
            "torch_version": torch.__version__,
        },
        paths["checkpoint"],
    )
    _json_dump(paths["history"], history)
    _json_dump(paths["phase"], phase)
    plot_training_history(
        history,
        paths["training_plot"],
        title=f"{config.model.n_layers}-layer training dynamics",
        warmup_step=config.warmup_steps,
        vocabulary_chance=1.0 / config.task.train_vocab_size,
        candidate_guess_baseline=1.0 / config.task.associative_pairs,
    )
    summary = {
        "checkpoint": str(paths["checkpoint"]),
        "history": str(paths["history"]),
        "training_plot": str(paths["training_plot"]),
        "device": str(device),
        "elapsed_seconds": elapsed,
        "final_evaluation": final_evaluation,
        "phase_change": phase,
    }
    return model, summary


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "auto",
) -> tuple[InductionTransformer, ExperimentConfig, dict[str, object]]:
    resolved_device = resolve_device(device)
    payload = torch.load(
        Path(checkpoint_path),
        map_location=resolved_device,
        weights_only=False,
    )
    config = ExperimentConfig.from_dict(payload["config"])
    model = InductionTransformer(
        config.task,
        config.model,
        initialization_seed=config.seed,
    ).to(resolved_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, config, payload


def identify_heads(evaluation: dict[str, object]) -> dict[str, object]:
    induction = evaluation["induction_scores"]
    previous = evaluation["previous_token_scores"]
    final_layer = len(induction) - 1
    final_scores = [float(score) for score in induction[final_layer]]
    maximum = max(final_scores)
    threshold = max(0.35, 0.65 * maximum)
    suspected = [
        head for head, score in enumerate(final_scores) if score >= threshold
    ]
    if not suspected:
        suspected = [int(np.argmax(final_scores))]

    first_layer_previous = [float(score) for score in previous[0]]
    previous_partner = int(np.argmax(first_layer_previous))
    control_candidates: list[tuple[float, int, int]] = []
    for layer, layer_scores in enumerate(induction):
        for head, raw_induction_score in enumerate(layer_scores):
            if layer == final_layer and head in suspected:
                continue
            if layer == 0 and head == previous_partner:
                continue
            functional_score = max(
                float(raw_induction_score),
                float(previous[layer][head]),
            )
            control_candidates.append((functional_score, layer, head))
    controls = [
        {"layer": layer, "head": head}
        for _, layer, head in sorted(control_candidates)[:3]
    ]
    return {
        "induction_layer": final_layer,
        "suspected_induction_heads": suspected,
        "control_heads": controls,
        "previous_token_layer": 0,
        "previous_token_partner": previous_partner,
        "selection_threshold": threshold,
        "max_induction_score": maximum,
        "max_previous_token_score": first_layer_previous[previous_partner],
    }


def composition_proxies(model: InductionTransformer) -> list[dict[str, object]]:
    """Compute normalized adjacent-layer Q/K/V subspace overlap proxies.

    These are weight-space diagnostics, not causal proof. With row-vector
    notation, ``W_OV`` is the first head's value-output map and ``W_K`` is a
    later head's key map. A large ``||W_OV W_K||`` means that the later key
    projection reads directions written by the earlier head.
    """

    if len(model.blocks) < 2:
        return []
    rows: list[dict[str, object]] = []
    n_heads = model.model_config.n_heads
    d_head = model.model_config.d_head

    def normalized_product(left: torch.Tensor, right: torch.Tensor) -> float:
        denominator = torch.linalg.matrix_norm(left) * torch.linalg.matrix_norm(
            right
        )
        if float(denominator) == 0.0:
            return 0.0
        return float(torch.linalg.matrix_norm(left @ right) / denominator)

    with torch.inference_mode():
        for earlier_layer in range(len(model.blocks) - 1):
            earlier = model.blocks[earlier_layer].attention
            later = model.blocks[earlier_layer + 1].attention
            for earlier_head in range(n_heads):
                start = earlier_head * d_head
                stop = start + d_head
                w_v_earlier = earlier.v_proj.weight[start:stop].T
                w_o_earlier = earlier.out_proj.weight[:, start:stop].T
                w_ov = w_v_earlier @ w_o_earlier
                for later_head in range(n_heads):
                    later_start = later_head * d_head
                    later_stop = later_start + d_head
                    w_q = later.q_proj.weight[later_start:later_stop].T
                    w_k = later.k_proj.weight[later_start:later_stop].T
                    w_v = later.v_proj.weight[later_start:later_stop].T
                    rows.append(
                        {
                            "earlier_head": (
                                f"L{earlier_layer}H{earlier_head}"
                            ),
                            "later_head": (
                                f"L{earlier_layer + 1}H{later_head}"
                            ),
                            "q_composition_proxy": normalized_product(w_ov, w_q),
                            "k_composition_proxy": normalized_product(w_ov, w_k),
                            "v_composition_proxy": normalized_product(w_ov, w_v),
                        }
                    )
    return rows


def visualize(
    checkpoint_path: str | Path,
    *,
    artifact_dir: str | Path | None = None,
    device: str = "auto",
) -> dict[str, object]:
    model, config, _ = load_checkpoint(checkpoint_path, device=device)
    if artifact_dir is not None:
        config = replace(config, artifact_dir=str(artifact_dir))
    evaluation = evaluate(
        model,
        config,
        split="train",
        n_batches=max(config.eval_batches, 32),
        seed_offset=40_000,
    )
    heads = identify_heads(evaluation)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed + 40_001)
    device_obj = next(model.parameters()).device
    example = generate_batch(
        config.task,
        1,
        split="train",
        task_kind="associative",
        generator=generator,
        device=device_obj,
    )
    with torch.inference_mode():
        output = model(example.inputs, return_attentions=True)

    plot_root = config.artifacts / "plots"
    attention_path = plot_root / f"{config.run_name}_all_heads_attention.png"
    scores_path = plot_root / f"{config.run_name}_head_scores.png"
    plot_all_head_attention(output.attentions or (), example, attention_path)
    plot_head_scores(
        evaluation["induction_scores"],
        evaluation["previous_token_scores"],
        scores_path,
    )
    report = {
        "checkpoint": str(checkpoint_path),
        "evaluation": evaluation,
        "head_identification": heads,
        "attention_plot": str(attention_path),
        "head_scores_plot": str(scores_path),
        "example_tokens": example.inputs[0].cpu().tolist(),
        "example_induction_sources": example.induction_sources[0].cpu().tolist(),
        "composition_proxies": composition_proxies(model),
        "composition_proxy_caveat": (
            "Normalized weight-subspace overlap is a diagnostic, not a causal "
            "effect estimate and not the corrected full metric from Elhage et al."
        ),
    }
    report_path = config.artifacts / "metrics" / f"{config.run_name}_heads.json"
    _json_dump(report_path, report)
    report["report"] = str(report_path)
    return report


def _ablation_label(ablations: Mapping[int, Sequence[int]]) -> str:
    return ",".join(
        f"L{layer}H{head}"
        for layer in sorted(ablations)
        for head in sorted(ablations[layer])
    )


def run_ablation(
    checkpoint_path: str | Path,
    *,
    artifact_dir: str | Path | None = None,
    device: str = "auto",
) -> dict[str, object]:
    model, config, _ = load_checkpoint(checkpoint_path, device=device)
    if artifact_dir is not None:
        config = replace(config, artifact_dir=str(artifact_dir))
    baseline = evaluate(
        model,
        config,
        split="train",
        n_batches=max(config.eval_batches, 64),
        seed_offset=50_000,
    )
    heads = identify_heads(baseline)
    induction_layer = int(heads["induction_layer"])
    suspected = [int(head) for head in heads["suspected_induction_heads"]]
    controls = [
        (int(location["layer"]), int(location["head"]))
        for location in heads["control_heads"]
    ]
    previous_layer = int(heads["previous_token_layer"])
    previous_head = int(heads["previous_token_partner"])

    conditions: list[tuple[str, dict[int, list[int]]]] = [
        ("full_model", {}),
        (
            "all_induction_heads",
            {induction_layer: suspected},
        ),
    ]
    if controls:
        matched_induction = suspected[: len(controls)]
        grouped_controls: dict[int, list[int]] = {}
        for layer, head in controls:
            grouped_controls.setdefault(layer, []).append(head)
        conditions.extend(
            [
                (
                    "matched_induction_heads",
                    {induction_layer: matched_induction},
                ),
                ("all_control_heads", grouped_controls),
            ]
        )
    conditions.extend(
        (
            f"induction_{_ablation_label({induction_layer: [head]})}",
            {induction_layer: [head]},
        )
        for head in suspected
    )
    conditions.extend(
        (
            f"control_{_ablation_label({layer: [head]})}",
            {layer: [head]},
        )
        for layer, head in controls
    )
    conditions.append(
        (
            f"previous_token_partner_{_ablation_label({previous_layer: [previous_head]})}",
            {previous_layer: [previous_head]},
        )
    )

    rows: list[dict[str, object]] = []
    for condition, ablations in conditions:
        metrics = (
            baseline
            if not ablations
            else evaluate(
                model,
                config,
                split="train",
                n_batches=max(config.eval_batches, 64),
                seed_offset=50_000,
                ablations=ablations,
                collect_attention_scores=True,
            )
        )
        row = {
            "condition": condition,
            "ablated_heads": _ablation_label(ablations) if ablations else "none",
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "loss_increase": float(metrics["loss"]) - float(baseline["loss"]),
            "accuracy_drop": float(baseline["accuracy"])
            - float(metrics["accuracy"]),
        }
        if "induction_scores" in metrics:
            row["max_induction_score_after_ablation"] = max(
                max(layer) for layer in metrics["induction_scores"]
            )
        rows.append(row)

    metrics_root = config.artifacts / "metrics"
    metrics_root.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_root / f"{config.run_name}_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_path = config.artifacts / "plots" / f"{config.run_name}_ablation.png"
    plot_ablation_results(
        rows,
        plot_path,
        vocabulary_chance=1.0 / config.task.train_vocab_size,
        candidate_guess_baseline=1.0 / config.task.associative_pairs,
    )
    report = {
        "head_identification": heads,
        "rows": rows,
        "csv": str(csv_path),
        "plot": str(plot_path),
        "method": (
            "Zero ablation after attention-weighted value aggregation and before "
            "the multi-head output projection; identical held-out examples are "
            "used for every condition."
        ),
        "evaluation_task": "randomized single-query associative recall",
    }
    report_path = metrics_root / f"{config.run_name}_ablation.json"
    _json_dump(report_path, report)
    report["report"] = str(report_path)
    return report


def run_ood(
    checkpoint_path: str | Path,
    *,
    artifact_dir: str | Path | None = None,
    device: str = "auto",
) -> dict[str, object]:
    model, config, _ = load_checkpoint(checkpoint_path, device=device)
    if artifact_dir is not None:
        config = replace(config, artifact_dir=str(artifact_dir))
    train_metrics = evaluate(
        model,
        config,
        split="train",
        n_batches=max(config.eval_batches, 64),
        seed_offset=60_000,
        task_kind="associative",
    )
    ood_metrics = evaluate(
        model,
        config,
        split="ood",
        n_batches=max(config.eval_batches, 64),
        seed_offset=60_000,
        task_kind="associative",
    )
    chance = 1.0 / config.task.ood_vocab_size
    report = {
        "train_token_ids": list(config.task.train_token_ids),
        "ood_token_ids": list(config.task.ood_token_ids),
        "train_metrics": train_metrics,
        "ood_metrics": ood_metrics,
        "chance_accuracy": chance,
        "positive_generalization_criterion": "OOD accuracy >= 0.80",
        "positive_generalization": float(ood_metrics["accuracy"]) >= 0.80,
        "embedding_protocol": (
            "Token vectors are fixed random vectors initialized before training. "
            "OOD IDs never occur as inputs or targets, and their logits are masked "
            "out during training."
        ),
    }
    report_path = config.artifacts / "metrics" / f"{config.run_name}_ood.json"
    _json_dump(report_path, report)
    report["report"] = str(report_path)
    return report


def compare_architectures(
    one_layer_checkpoint: str | Path,
    two_layer_checkpoint: str | Path,
    *,
    artifact_dir: str | Path = "artifacts",
    device: str = "auto",
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for label, checkpoint in (
        ("1 layer", one_layer_checkpoint),
        ("2 layers", two_layer_checkpoint),
    ):
        model, config, _ = load_checkpoint(checkpoint, device=device)
        metrics = evaluate(
            model,
            config,
            split="train",
            n_batches=max(config.eval_batches, 64),
            seed_offset=70_000,
            task_kind="associative",
        )
        rows.append(
            {
                "model": label,
                "checkpoint": str(checkpoint),
                "loss": float(metrics["loss"]),
                "accuracy": float(metrics["accuracy"]),
                "max_induction_score": max(
                    max(layer) for layer in metrics["induction_scores"]
                ),
                "max_layer0_previous_token_score": max(
                    metrics["previous_token_scores"][0]
                ),
            }
        )
    root = Path(artifact_dir)
    plot_path = root / "plots" / "architecture_comparison.png"
    plot_architecture_comparison(
        rows,
        plot_path,
        candidate_guess_baseline=1.0 / config.task.associative_pairs,
    )
    report = {
        "rows": rows,
        "plot": str(plot_path),
        "structural_test": (
            "The models share task, width, head count, optimizer, and training "
            "schedule; only the number of attention layers differs."
        ),
    }
    report_path = root / "metrics" / "architecture_comparison.json"
    _json_dump(report_path, report)
    report["report"] = str(report_path)
    return report


def run_all(config: ExperimentConfig) -> dict[str, object]:
    two_config = replace(
        config,
        model=replace(config.model, n_layers=2),
        run_name="two_layer",
    )
    one_config = replace(
        config,
        model=replace(config.model, n_layers=1),
        run_name="one_layer",
    )
    _, two_training = train(two_config)
    _, one_training = train(one_config)
    two_checkpoint = two_training["checkpoint"]
    one_checkpoint = one_training["checkpoint"]

    visualization = visualize(
        two_checkpoint,
        artifact_dir=config.artifact_dir,
        device=config.device,
    )
    ablation = run_ablation(
        two_checkpoint,
        artifact_dir=config.artifact_dir,
        device=config.device,
    )
    comparison = compare_architectures(
        one_checkpoint,
        two_checkpoint,
        artifact_dir=config.artifact_dir,
        device=config.device,
    )
    ood = run_ood(
        two_checkpoint,
        artifact_dir=config.artifact_dir,
        device=config.device,
    )
    report = {
        "two_layer_training": two_training,
        "one_layer_training": one_training,
        "visualization": visualization,
        "ablation": ablation,
        "architecture_comparison": comparison,
        "ood": ood,
    }
    report_path = config.artifacts / "metrics" / "full_experiment_summary.json"
    _json_dump(report_path, report)
    report["report"] = str(report_path)
    return report


def make_config(
    *,
    layers: int,
    steps: int,
    batch_size: int,
    eval_interval: int,
    eval_batches: int,
    learning_rate: float,
    warmup_steps: int,
    seed: int,
    device: str,
    artifact_dir: str,
    run_name: str,
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(n_layers=layers),
        steps=steps,
        batch_size=batch_size,
        eval_interval=eval_interval,
        eval_batches=eval_batches,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        seed=seed,
        device=device,
        artifact_dir=artifact_dir,
        run_name=run_name,
    )
