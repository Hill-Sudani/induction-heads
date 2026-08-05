import torch

from induction_heads.config import TaskConfig
from induction_heads.data import allowed_output_mask, generate_batch


def test_batch_encodes_random_associations_and_exact_sources() -> None:
    config = TaskConfig(
        min_pattern_length=3,
        max_pattern_length=6,
        max_prefix_length=2,
        train_vocab_size=16,
        ood_vocab_size=16,
    )
    generator = torch.Generator().manual_seed(7)
    batch = generate_batch(config, 8, generator=generator)

    assert batch.inputs.shape == (8, config.model_sequence_length)
    assert batch.loss_mask.shape == (8, config.model_sequence_length)
    for row in range(batch.inputs.shape[0]):
        query_positions = batch.loss_mask[row].nonzero().flatten()
        assert config.min_pattern_length - 1 <= len(query_positions)
        assert len(query_positions) <= config.max_pattern_length - 1
        for query_position in query_positions:
            source = batch.induction_sources[row, query_position]
            assert batch.inputs[row, query_position] == batch.inputs[row, source - 1]
            assert batch.targets[row, query_position] == batch.inputs[row, source]


def test_train_and_ood_token_sets_are_disjoint() -> None:
    config = TaskConfig()
    train_mask = allowed_output_mask(config, "train")
    ood_mask = allowed_output_mask(config, "ood")

    assert not torch.any(train_mask & ood_mask)
    assert train_mask.sum().item() == config.train_vocab_size
    assert ood_mask.sum().item() == config.ood_vocab_size


def test_associative_batch_has_no_positional_key_value_shortcut() -> None:
    config = TaskConfig(
        min_pattern_length=3,
        max_pattern_length=6,
        max_prefix_length=2,
        associative_pairs=3,
        train_vocab_size=16,
        ood_vocab_size=16,
    )
    batch = generate_batch(
        config,
        12,
        task_kind="associative",
        generator=torch.Generator().manual_seed(11),
    )

    assert batch.loss_mask.sum().item() == 12
    for row in range(12):
        destination = batch.loss_mask[row].nonzero().item()
        source = int(batch.induction_sources[row, destination])
        assert batch.inputs[row, destination] == batch.inputs[row, source - 1]
        assert batch.targets[row, destination] == batch.inputs[row, source]
