import torch

from induction_heads.config import TaskConfig
from induction_heads.data import generate_batch
from induction_heads.metrics import (
    detect_phase_change,
    induction_scores,
    previous_token_scores,
)


def test_mechanistic_scores_read_the_declared_attention_cells() -> None:
    task = TaskConfig(
        min_pattern_length=3,
        max_pattern_length=6,
        max_prefix_length=2,
        train_vocab_size=16,
        ood_vocab_size=16,
    )
    batch = generate_batch(task, 2, generator=torch.Generator().manual_seed(9))
    batch_size, sequence_length = batch.inputs.shape
    attention = torch.zeros(batch_size, 1, sequence_length, sequence_length)

    for row in range(batch_size):
        for destination in range(sequence_length):
            attention[row, 0, destination, : destination + 1] = 1 / (
                destination + 1
            )
        for destination in batch.loss_mask[row].nonzero().flatten():
            attention[row, 0, destination] = 0
            source = batch.induction_sources[row, destination]
            attention[row, 0, destination, source] = 1
        for destination in batch.previous_token_mask[row].nonzero().flatten():
            attention[row, 0, destination] = 0
            attention[row, 0, destination, destination - 1] = 1

    assert torch.allclose(induction_scores([attention], batch), torch.ones(1, 1))
    assert torch.allclose(
        previous_token_scores([attention], batch), torch.ones(1, 1)
    )


def test_phase_change_detector_uses_declared_thresholds() -> None:
    history = [
        {"step": 0, "validation_accuracy": 0.03, "validation_loss": 3.4},
        {"step": 100, "validation_accuracy": 0.12, "validation_loss": 3.0},
        {"step": 150, "validation_accuracy": 0.50, "validation_loss": 1.8},
        {"step": 200, "validation_accuracy": 0.85, "validation_loss": 0.6},
        {"step": 1000, "validation_accuracy": 0.99, "validation_loss": 0.1},
    ]

    result = detect_phase_change(history)

    assert result["detected"] is True
    assert result["transition_width_steps"] == 50
