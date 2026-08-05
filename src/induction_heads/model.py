from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from induction_heads.config import ModelConfig, TaskConfig


@dataclass
class ModelOutput:
    logits: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None = None


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with intervention-friendly head outputs."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        max_sequence_length: int,
    ) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        inner_dim = config.n_heads * config.d_head

        self.q_proj = nn.Linear(config.d_model, inner_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, inner_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, inner_dim, bias=False)
        self.out_proj = nn.Linear(inner_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    max_sequence_length,
                    max_sequence_length,
                    dtype=torch.bool,
                )
            ),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_vectors: torch.Tensor,
        ablate_heads: Sequence[int] = (),
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, sequence_length, _ = x.shape

        def split_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.view(
                batch_size, sequence_length, self.n_heads, self.d_head
            ).transpose(1, 2)

        # "Shortformer" positions affect where a head attends (Q and K) but
        # never become content carried in the residual stream or values.
        qk_input = x + position_vectors
        queries = split_heads(self.q_proj(qk_input))
        keys = split_heads(self.k_proj(qk_input))
        values = split_heads(self.v_proj(x))

        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.d_head)
        causal = self.causal_mask[:sequence_length, :sequence_length]
        scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        head_outputs = attention @ values
        if ablate_heads:
            head_outputs = head_outputs.clone()
            head_outputs[:, list(ablate_heads), :, :] = 0.0

        combined = head_outputs.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.n_heads * self.d_head
        )
        output = self.out_proj(combined)
        return output, attention if return_attention else None


class AttentionBlock(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        *,
        max_sequence_length: int,
    ) -> None:
        super().__init__()
        self.attention = CausalSelfAttention(
            config, max_sequence_length=max_sequence_length
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_vectors: torch.Tensor,
        ablate_heads: Sequence[int] = (),
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        update, attention = self.attention(
            x,
            position_vectors=position_vectors,
            ablate_heads=ablate_heads,
            return_attention=return_attention,
        )
        return x + update, attention


class InductionTransformer(nn.Module):
    """A decoder-only, attention-only transformer built for circuit analysis."""

    def __init__(
        self,
        task_config: TaskConfig,
        model_config: ModelConfig,
        *,
        initialization_seed: int,
    ) -> None:
        super().__init__()
        task_config.validate()
        model_config.validate()
        self.task_config = task_config
        self.model_config = model_config

        init_generator = torch.Generator(device="cpu")
        init_generator.manual_seed(initialization_seed)
        token_vectors = torch.randn(
            task_config.vocab_size,
            model_config.d_model,
            generator=init_generator,
        )
        token_vectors = F.normalize(token_vectors, dim=-1)
        self.token_embedding = nn.Embedding.from_pretrained(
            token_vectors,
            freeze=model_config.freeze_token_embeddings,
        )
        self.position_embedding = nn.Embedding(
            task_config.model_sequence_length,
            model_config.d_model,
        )
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [
                AttentionBlock(
                    model_config,
                    max_sequence_length=task_config.model_sequence_length,
                )
                for _ in range(model_config.n_layers)
            ]
        )
        self._initialize_attention_weights()

    def _initialize_attention_weights(self) -> None:
        for block in self.blocks:
            for projection in (
                block.attention.q_proj,
                block.attention.k_proj,
                block.attention.v_proj,
                block.attention.out_proj,
            ):
                nn.init.normal_(
                    projection.weight,
                    mean=0.0,
                    std=0.02,
                )

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        ablations: Mapping[int, Sequence[int]] | None = None,
        return_attentions: bool = False,
    ) -> ModelOutput:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        sequence_length = token_ids.shape[1]
        if sequence_length > self.task_config.model_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds configured maximum "
                f"{self.task_config.model_sequence_length}"
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        x = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)
        attentions: list[torch.Tensor] = []
        ablations = ablations or {}

        for layer_index, block in enumerate(self.blocks):
            x, attention = block(
                x,
                position_vectors=position_vectors,
                ablate_heads=ablations.get(layer_index, ()),
                return_attention=return_attentions,
            )
            if attention is not None:
                attentions.append(attention)

        logits = F.linear(x, self.token_embedding.weight)
        return ModelOutput(
            logits=logits,
            attentions=tuple(attentions) if return_attentions else None,
        )
