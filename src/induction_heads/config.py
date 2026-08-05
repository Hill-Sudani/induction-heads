from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TaskConfig:
    """Configuration for the variable-length repeated-sequence task."""

    train_vocab_size: int = 32
    ood_vocab_size: int = 32
    min_pattern_length: int = 5
    max_pattern_length: int = 12
    max_prefix_length: int = 4
    associative_pairs: int = 4
    bos_token_id: int = 0
    separator_token_id: int = 1
    padding_token_id: int = 2

    @property
    def train_token_start(self) -> int:
        return 3

    @property
    def train_token_ids(self) -> tuple[int, ...]:
        start = self.train_token_start
        return tuple(range(start, start + self.train_vocab_size))

    @property
    def ood_token_ids(self) -> tuple[int, ...]:
        start = self.train_token_start + self.train_vocab_size
        return tuple(range(start, start + self.ood_vocab_size))

    @property
    def vocab_size(self) -> int:
        return 3 + self.train_vocab_size + self.ood_vocab_size

    @property
    def full_sequence_length(self) -> int:
        # BOS + prefix + SEP + first pattern + SEP + repeated pattern.
        return 3 + self.max_prefix_length + 2 * self.max_pattern_length

    @property
    def model_sequence_length(self) -> int:
        # The last answer is a target, not an input token.
        return self.full_sequence_length - 1

    def validate(self) -> None:
        if self.min_pattern_length < 2:
            raise ValueError("min_pattern_length must be at least 2")
        if self.max_pattern_length < self.min_pattern_length:
            raise ValueError(
                "max_pattern_length must be at least min_pattern_length"
            )
        if self.max_prefix_length < 0:
            raise ValueError("max_prefix_length cannot be negative")
        required = max(
            self.max_pattern_length + self.max_prefix_length,
            2 * self.associative_pairs + self.max_prefix_length,
        )
        if self.train_vocab_size < required:
            raise ValueError(
                f"train_vocab_size must be at least max_pattern_length + "
                f"max_prefix_length ({required}) so generated content can be "
                "unique within an example"
            )
        if self.ood_vocab_size < required:
            raise ValueError(
                f"ood_vocab_size must be at least max_pattern_length + "
                f"max_prefix_length ({required}) so the OOD task has the "
                "same structure"
            )
        if self.associative_pairs < 2:
            raise ValueError("associative_pairs must be at least 2")


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the deliberately small attention-only transformer."""

    n_layers: int = 2
    n_heads: int = 4
    d_model: int = 64
    d_head: int = 16
    freeze_token_embeddings: bool = True
    dropout: float = 0.0

    def validate(self) -> None:
        if self.n_layers < 1:
            raise ValueError("n_layers must be at least 1")
        if self.n_heads < 1:
            raise ValueError("n_heads must be at least 1")
        if self.d_model < 1 or self.d_head < 1:
            raise ValueError("d_model and d_head must be positive")


@dataclass(frozen=True)
class ExperimentConfig:
    """All settings needed to reproduce one training run."""

    task: TaskConfig = field(default_factory=TaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 42
    steps: int = 700
    warmup_steps: int = 250
    batch_size: int = 256
    learning_rate: float = 3e-3
    eval_interval: int = 25
    eval_batches: int = 16
    device: str = "auto"
    artifact_dir: str = "artifacts"
    run_name: str = "two_layer"

    def validate(self) -> None:
        self.task.validate()
        self.model.validate()
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if not 0 <= self.warmup_steps < self.steps:
            raise ValueError("warmup_steps must be in [0, steps)")
        if self.batch_size < 1 or self.eval_batches < 1:
            raise ValueError("batch_size and eval_batches must be positive")
        if self.eval_interval < 1:
            raise ValueError("eval_interval must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

    @property
    def artifacts(self) -> Path:
        return Path(self.artifact_dir)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ExperimentConfig":
        return cls(
            task=TaskConfig(**values["task"]),
            model=ModelConfig(**values["model"]),
            **{
                key: value
                for key, value in values.items()
                if key not in {"task", "model"}
            },
        )
