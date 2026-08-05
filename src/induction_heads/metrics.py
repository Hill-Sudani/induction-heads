from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch.nn import functional as F

from induction_heads.data import TaskBatch


@dataclass(frozen=True)
class BehavioralMetrics:
    loss: float
    accuracy: float


def mask_logits(
    logits: torch.Tensor,
    allowed_tokens: torch.Tensor,
) -> torch.Tensor:
    if allowed_tokens.shape != (logits.shape[-1],):
        raise ValueError("allowed_tokens must have shape [vocab_size]")
    return logits.masked_fill(
        ~allowed_tokens.view(1, 1, -1),
        torch.finfo(logits.dtype).min,
    )


def masked_loss_and_accuracy(
    logits: torch.Tensor,
    batch: TaskBatch,
    allowed_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    restricted_logits = mask_logits(logits, allowed_tokens)
    token_losses = F.cross_entropy(
        restricted_logits.transpose(1, 2),
        batch.targets,
        reduction="none",
    )
    selected_losses = token_losses[batch.loss_mask]
    predictions = restricted_logits.argmax(dim=-1)
    selected_accuracy = (
        predictions[batch.loss_mask] == batch.targets[batch.loss_mask]
    ).float()
    return selected_losses.mean(), selected_accuracy.mean()


def induction_scores(
    attentions: Sequence[torch.Tensor],
    batch: TaskBatch,
) -> torch.Tensor:
    """Mean attention from each query key to its correct context value."""

    source_positions = batch.induction_sources.clamp_min(0)
    query_mask = batch.induction_sources >= 0
    layer_scores = []
    for attention in attentions:
        # attention: [batch, head, destination, source]
        requested_sources = source_positions[:, None, :, None].expand(
            -1, attention.shape[1], -1, 1
        )
        selected = attention.gather(-1, requested_sources).squeeze(-1)
        expanded_mask = query_mask[:, None, :].expand_as(selected)
        score = (selected * expanded_mask).sum(dim=(0, 2))
        score = score / expanded_mask.sum(dim=(0, 2)).clamp_min(1)
        layer_scores.append(score)
    return torch.stack(layer_scores)


def previous_token_scores(
    attentions: Sequence[torch.Tensor],
    batch: TaskBatch,
) -> torch.Tensor:
    """Mean attention to position t-1 at context-value destinations."""

    sequence_length = batch.inputs.shape[1]
    previous_positions = torch.arange(
        sequence_length, device=batch.inputs.device
    ).sub(1).clamp_min(0)
    layer_scores = []
    for attention in attentions:
        requested_sources = previous_positions.view(1, 1, -1, 1).expand(
            attention.shape[0], attention.shape[1], -1, 1
        )
        selected = attention.gather(-1, requested_sources).squeeze(-1)
        expanded_mask = batch.previous_token_mask[:, None, :].expand_as(selected)
        score = (selected * expanded_mask).sum(dim=(0, 2))
        score = score / expanded_mask.sum(dim=(0, 2)).clamp_min(1)
        layer_scores.append(score)
    return torch.stack(layer_scores)


def detect_phase_change(
    history: list[dict[str, object]],
    *,
    accuracy_key: str = "validation_accuracy",
    loss_key: str = "validation_loss",
    start_step: int = 0,
    end_step: int | None = None,
) -> dict[str, object]:
    """Apply a pre-declared operational test for an abrupt transition.

    We call a stage phase-change-like when, after the last measurement below
    20% accuracy, it reaches 80% within 200 optimization steps and at least one
    logged interval gains 10 percentage points. The absolute step window avoids
    making the answer depend on how long training continues after convergence.
    This is a descriptive diagnostic, not a universal definition of a phase
    transition.
    """

    eval_rows = [
        row
        for row in history
        if accuracy_key in row
        and int(row["step"]) >= start_step
        and (end_step is None or int(row["step"]) <= end_step)
    ]
    if len(eval_rows) < 2:
        return {
            "detected": False,
            "reason": "fewer than two validation measurements",
        }

    steps = [int(row["step"]) for row in eval_rows]
    accuracies = [float(row[accuracy_key]) for row in eval_rows]
    losses = [float(row[loss_key]) for row in eval_rows]
    first_high = next(
        (step for step, accuracy in zip(steps, accuracies) if accuracy >= 0.80),
        None,
    )
    high_index = steps.index(first_high) if first_high is not None else None
    last_below_index = (
        max(
            (
                index
                for index, accuracy in enumerate(accuracies[: high_index + 1])
                if accuracy < 0.20
            ),
            default=None,
        )
        if high_index is not None
        else None
    )
    transition_start_index = (
        last_below_index + 1 if last_below_index is not None else None
    )
    transition_start = (
        steps[transition_start_index]
        if transition_start_index is not None
        and transition_start_index < len(steps)
        else None
    )
    accuracy_jumps = [
        accuracies[index] - accuracies[index - 1]
        for index in range(1, len(accuracies))
    ]
    loss_drops = [
        losses[index - 1] - losses[index]
        for index in range(1, len(losses))
    ]
    max_jump_index = max(
        range(len(accuracy_jumps)), key=accuracy_jumps.__getitem__
    )
    max_drop_index = max(range(len(loss_drops)), key=loss_drops.__getitem__)

    transition_width = (
        first_high - transition_start
        if transition_start is not None and first_high is not None
        else None
    )
    detected = bool(
        transition_width is not None
        and transition_width <= 200
        and accuracy_jumps[max_jump_index] >= 0.10
    )
    return {
        "detected": detected,
        "criterion": (
            "after the last measurement below 20% accuracy, reach 80% within "
            "200 steps and show >=10 percentage-point gain in one interval"
        ),
        "analysis_start_step": start_step,
        "analysis_end_step": end_step,
        "transition_start_step": transition_start,
        "first_step_at_80pct_accuracy": first_high,
        "transition_width_steps": transition_width,
        "max_accuracy_jump": accuracy_jumps[max_jump_index],
        "max_accuracy_jump_ending_step": steps[max_jump_index + 1],
        "max_validation_loss_drop": loss_drops[max_drop_index],
        "max_loss_drop_ending_step": steps[max_drop_index + 1],
    }
