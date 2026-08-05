from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from induction_heads.config import TaskConfig

Split = Literal["train", "ood"]
TaskKind = Literal["repeated", "associative"]


@dataclass
class TaskBatch:
    """A batch plus the exact positions used by mechanistic evaluators."""

    inputs: torch.Tensor
    targets: torch.Tensor
    loss_mask: torch.Tensor
    induction_sources: torch.Tensor
    previous_token_mask: torch.Tensor
    full_tokens: torch.Tensor
    actual_lengths: torch.Tensor

    def to(self, device: torch.device | str) -> "TaskBatch":
        return TaskBatch(
            inputs=self.inputs.to(device),
            targets=self.targets.to(device),
            loss_mask=self.loss_mask.to(device),
            induction_sources=self.induction_sources.to(device),
            previous_token_mask=self.previous_token_mask.to(device),
            full_tokens=self.full_tokens.to(device),
            actual_lengths=self.actual_lengths.to(device),
        )


def _split_bounds(config: TaskConfig, split: Split) -> tuple[int, int]:
    if split == "train":
        start = config.train_token_start
        return start, config.train_vocab_size
    if split == "ood":
        start = config.train_token_start + config.train_vocab_size
        return start, config.ood_vocab_size
    raise ValueError(f"Unknown split: {split}")


def allowed_output_mask(
    config: TaskConfig,
    split: Split,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a vocabulary mask that prevents train/OOD output leakage."""

    start, size = _split_bounds(config, split)
    mask = torch.zeros(config.vocab_size, dtype=torch.bool, device=device)
    mask[start : start + size] = True
    return mask


def generate_batch(
    config: TaskConfig,
    batch_size: int,
    *,
    split: Split = "train",
    task_kind: TaskKind = "repeated",
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> TaskBatch:
    if task_kind == "repeated":
        return _generate_repeated_batch(
            config,
            batch_size,
            split=split,
            generator=generator,
            device=device,
        )
    if task_kind == "associative":
        return _generate_associative_batch(
            config,
            batch_size,
            split=split,
            generator=generator,
            device=device,
        )
    raise ValueError(f"Unknown task kind: {task_kind}")


def _generate_repeated_batch(
    config: TaskConfig,
    batch_size: int,
    *,
    split: Split,
    generator: torch.Generator | None,
    device: torch.device | str,
) -> TaskBatch:
    """Generate variable-length random patterns followed by exact repetitions.

    A full example has the form

        BOS [random prefix] SEP A B C D SEP A B C D [PAD ...]

    Loss is measured on the repeated pattern wherever the next token is another
    pattern token. At the second ``A``, for example, the target is ``B`` and the
    correct induction source is the ``B`` after the first ``A``. Pattern and
    prefix lengths vary independently, preventing a one-layer model from
    learning one fixed positional offset. Content tokens are unique inside an
    example, so every declared induction source is unambiguous.
    """

    config.validate()
    start, split_size = _split_bounds(config, split)
    max_content = config.max_pattern_length + config.max_prefix_length
    random_scores = torch.rand(batch_size, split_size, generator=generator)
    sampled = random_scores.topk(max_content, dim=-1).indices + start
    patterns = sampled[:, : config.max_pattern_length]
    prefixes = sampled[
        :,
        config.max_pattern_length : config.max_pattern_length
        + config.max_prefix_length,
    ]
    pattern_lengths = torch.randint(
        config.min_pattern_length,
        config.max_pattern_length + 1,
        (batch_size,),
        generator=generator,
    )
    prefix_lengths = torch.randint(
        0,
        config.max_prefix_length + 1,
        (batch_size,),
        generator=generator,
    )

    full_tokens = torch.full(
        (batch_size, config.full_sequence_length),
        config.padding_token_id,
        dtype=torch.long,
    )
    full_tokens[:, 0] = config.bos_token_id
    loss_mask = torch.zeros(
        batch_size, config.model_sequence_length, dtype=torch.bool
    )
    induction_sources = torch.full(
        (batch_size, config.model_sequence_length), -1, dtype=torch.long
    )
    previous_token_mask = torch.zeros(
        batch_size, config.model_sequence_length, dtype=torch.bool
    )
    actual_lengths = torch.empty(batch_size, dtype=torch.long)

    for row in range(batch_size):
        prefix_length = int(prefix_lengths[row])
        pattern_length = int(pattern_lengths[row])
        first_separator = 1 + prefix_length
        first_pattern_start = first_separator + 1
        second_separator = first_pattern_start + pattern_length
        repeated_pattern_start = second_separator + 1
        actual_length = repeated_pattern_start + pattern_length

        if prefix_length:
            full_tokens[row, 1:first_separator] = prefixes[row, :prefix_length]
        full_tokens[row, first_separator] = config.separator_token_id
        pattern = patterns[row, :pattern_length]
        full_tokens[
            row, first_pattern_start:first_pattern_start + pattern_length
        ] = pattern
        full_tokens[row, second_separator] = config.separator_token_id
        full_tokens[
            row, repeated_pattern_start:repeated_pattern_start + pattern_length
        ] = pattern
        actual_lengths[row] = actual_length

        destinations = torch.arange(
            repeated_pattern_start,
            repeated_pattern_start + pattern_length - 1,
        )
        sources = torch.arange(
            first_pattern_start + 1,
            first_pattern_start + pattern_length,
        )
        loss_mask[row, destinations] = True
        induction_sources[row, destinations] = sources
        previous_token_mask[row, sources] = True

    inputs = full_tokens[:, :-1]
    targets = full_tokens[:, 1:]
    batch = TaskBatch(
        inputs=inputs,
        targets=targets,
        loss_mask=loss_mask,
        induction_sources=induction_sources,
        previous_token_mask=previous_token_mask,
        full_tokens=full_tokens,
        actual_lengths=actual_lengths,
    )
    return batch.to(device)


def _generate_associative_batch(
    config: TaskConfig,
    batch_size: int,
    *,
    split: Split,
    generator: torch.Generator | None,
    device: torch.device | str,
) -> TaskBatch:
    """Generate one randomized associative-recall query per example.

    Example:

        BOS [prefix] SEP A B C D E F G H SEP E F [PAD ...]

    Here the context associations are ``A->B, C->D, E->F, G->H``. Pair order,
    query identity, prefix length, and all content tokens are resampled for
    every example. A one-layer head can locate the earlier ``E`` but cannot
    causally read the following ``F`` while attending to ``E``.
    """

    config.validate()
    start, split_size = _split_bounds(config, split)
    n_pairs = config.associative_pairs
    max_content = 2 * n_pairs + config.max_prefix_length
    random_scores = torch.rand(batch_size, split_size, generator=generator)
    sampled = random_scores.topk(max_content, dim=-1).indices + start
    keys = sampled[:, :n_pairs]
    values = sampled[:, n_pairs : 2 * n_pairs]
    prefixes = sampled[:, 2 * n_pairs :]
    query_indices = torch.randint(
        n_pairs, (batch_size,), generator=generator
    )
    prefix_lengths = torch.randint(
        0,
        config.max_prefix_length + 1,
        (batch_size,),
        generator=generator,
    )

    full_tokens = torch.full(
        (batch_size, config.full_sequence_length),
        config.padding_token_id,
        dtype=torch.long,
    )
    full_tokens[:, 0] = config.bos_token_id
    loss_mask = torch.zeros(
        batch_size, config.model_sequence_length, dtype=torch.bool
    )
    induction_sources = torch.full(
        (batch_size, config.model_sequence_length), -1, dtype=torch.long
    )
    previous_token_mask = torch.zeros(
        batch_size, config.model_sequence_length, dtype=torch.bool
    )
    actual_lengths = torch.empty(batch_size, dtype=torch.long)

    for row in range(batch_size):
        prefix_length = int(prefix_lengths[row])
        query_index = int(query_indices[row])
        first_separator = 1 + prefix_length
        context_start = first_separator + 1
        second_separator = context_start + 2 * n_pairs
        query_position = second_separator + 1
        actual_length = query_position + 2

        if prefix_length:
            full_tokens[row, 1:first_separator] = prefixes[row, :prefix_length]
        full_tokens[row, first_separator] = config.separator_token_id
        context = torch.stack((keys[row], values[row]), dim=-1).reshape(-1)
        full_tokens[row, context_start:second_separator] = context
        full_tokens[row, second_separator] = config.separator_token_id
        full_tokens[row, query_position] = keys[row, query_index]
        full_tokens[row, query_position + 1] = values[row, query_index]
        actual_lengths[row] = actual_length

        source_position = context_start + 2 * query_index + 1
        loss_mask[row, query_position] = True
        induction_sources[row, query_position] = source_position
        context_value_positions = context_start + 1 + 2 * torch.arange(n_pairs)
        previous_token_mask[row, context_value_positions] = True

    batch = TaskBatch(
        inputs=full_tokens[:, :-1],
        targets=full_tokens[:, 1:],
        loss_mask=loss_mask,
        induction_sources=induction_sources,
        previous_token_mask=previous_token_mask,
        full_tokens=full_tokens,
        actual_lengths=actual_lengths,
    )
    return batch.to(device)
