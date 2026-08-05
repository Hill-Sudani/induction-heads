import torch

from induction_heads.config import ModelConfig, TaskConfig
from induction_heads.data import generate_batch
from induction_heads.model import InductionTransformer


def test_forward_returns_causal_attention_for_every_head() -> None:
    task = TaskConfig(
        min_pattern_length=3,
        max_pattern_length=6,
        max_prefix_length=2,
        train_vocab_size=16,
        ood_vocab_size=16,
    )
    model_config = ModelConfig(n_layers=2, n_heads=2, d_model=16, d_head=8)
    model = InductionTransformer(task, model_config, initialization_seed=3)
    batch = generate_batch(task, 2, generator=torch.Generator().manual_seed(4))

    output = model(batch.inputs, return_attentions=True)

    assert output.logits.shape == (2, task.model_sequence_length, task.vocab_size)
    assert output.attentions is not None
    assert len(output.attentions) == 2
    for attention in output.attentions:
        assert attention.shape == (
            2,
            model_config.n_heads,
            task.model_sequence_length,
            task.model_sequence_length,
        )
        future = torch.triu(attention, diagonal=1)
        assert torch.count_nonzero(future).item() == 0
        assert torch.allclose(
            attention.sum(dim=-1),
            torch.ones_like(attention.sum(dim=-1)),
        )


def test_head_ablation_is_an_actual_forward_intervention() -> None:
    task = TaskConfig(
        min_pattern_length=3,
        max_pattern_length=6,
        max_prefix_length=2,
        train_vocab_size=16,
        ood_vocab_size=16,
    )
    model_config = ModelConfig(n_layers=2, n_heads=2, d_model=16, d_head=8)
    model = InductionTransformer(task, model_config, initialization_seed=5)
    batch = generate_batch(task, 2, generator=torch.Generator().manual_seed(6))

    full = model(batch.inputs).logits
    ablated = model(batch.inputs, ablations={1: [0]}).logits

    assert not torch.allclose(full, ablated)
