from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from induction_heads.data import TaskBatch

COLORS = {
    "navy": "#17324d",
    "blue": "#2474a6",
    "teal": "#16877c",
    "gold": "#d99b2b",
    "coral": "#d85b4b",
    "gray": "#66727d",
}


def _prepare_path(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_training_history(
    history: list[dict[str, object]],
    output_path: Path,
    *,
    title: str,
    warmup_step: int,
    vocabulary_chance: float,
    candidate_guess_baseline: float,
) -> None:
    _prepare_path(output_path)
    rows = [row for row in history if "validation_loss" in row]
    steps = np.array([int(row["step"]) for row in rows])
    losses = np.array([float(row["validation_loss"]) for row in rows])
    accuracies = np.array([float(row["validation_accuracy"]) for row in rows])
    induction = np.array(
        [
            max(max(layer) for layer in row["induction_scores"])
            for row in rows
        ]
    )
    previous = np.array(
        [
            max(row["previous_token_scores"][0])
            for row in rows
        ]
    )

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(10, 10),
        sharex=True,
    )
    figure.suptitle(title, fontsize=15, fontweight="bold")

    axes[0].plot(steps, losses, color=COLORS["navy"], linewidth=2)
    axes[0].set_ylabel("Validation loss")
    axes[0].grid(alpha=0.2)

    axes[1].plot(
        steps,
        accuracies,
        color=COLORS["teal"],
        linewidth=2,
        label="Task accuracy",
    )
    axes[1].axhline(
        vocabulary_chance,
        color=COLORS["gray"],
        linestyle="--",
        label="Vocabulary chance",
    )
    axes[1].axhline(
        candidate_guess_baseline,
        color=COLORS["blue"],
        linestyle=":",
        label="4-candidate guess",
    )
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.2)

    axes[2].plot(
        steps,
        induction,
        color=COLORS["coral"],
        linewidth=2,
        label="Best induction score",
    )
    axes[2].plot(
        steps,
        previous,
        color=COLORS["gold"],
        linewidth=2,
        label="Best layer-0 previous-token score",
    )
    axes[2].set_xlabel("Optimization step")
    axes[2].set_ylabel("Attention probability")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.2)
    for axis in axes:
        axis.axvline(
            warmup_step,
            color=COLORS["gray"],
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
        )
    axes[0].text(
        warmup_step + 8,
        axes[0].get_ylim()[1] * 0.90,
        "Associative-recall stage",
        color=COLORS["gray"],
    )

    figure.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.08,
        top=0.93,
        hspace=0.12,
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_all_head_attention(
    attentions: Iterable[torch.Tensor],
    batch: TaskBatch,
    output_path: Path,
) -> None:
    """Plot every head for the first example and mark induction target cells."""

    _prepare_path(output_path)
    attention_list = [tensor[0].detach().cpu().numpy() for tensor in attentions]
    n_layers = len(attention_list)
    n_heads = attention_list[0].shape[0]
    plotted_length = int(batch.actual_lengths[0].detach().cpu()) - 1
    tokens = batch.inputs[0, :plotted_length].detach().cpu().tolist()
    sources = (
        batch.induction_sources[0, :plotted_length].detach().cpu().tolist()
    )
    query_positions = [index for index, source in enumerate(sources) if source >= 0]

    figure, axes = plt.subplots(
        n_layers,
        n_heads,
        figsize=(4.7 * n_heads, 4.4 * n_layers),
        squeeze=False,
        layout="constrained",
    )
    image = None
    for layer in range(n_layers):
        for head in range(n_heads):
            axis = axes[layer, head]
            image = axis.imshow(
                attention_list[layer][head, :plotted_length, :plotted_length],
                origin="upper",
                aspect="equal",
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
            )
            for destination in query_positions:
                source = sources[destination]
                axis.add_patch(
                    Rectangle(
                        (source - 0.5, destination - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor=COLORS["coral"],
                        linewidth=1.2,
                    )
                )
            axis.set_title(f"Layer {layer}, head {head}")
            axis.set_xlabel("Source position")
            axis.set_ylabel("Destination position")

            tick_step = max(1, math.ceil(len(tokens) / 12))
            ticks = list(range(0, len(tokens), tick_step))
            axis.set_xticks(ticks, [str(tokens[tick]) for tick in ticks], rotation=90)
            axis.set_yticks(ticks, [str(tokens[tick]) for tick in ticks])

    if image is not None:
        figure.colorbar(
            image,
            ax=axes.ravel().tolist(),
            shrink=0.78,
            pad=0.015,
            label="Attention probability",
        )
    figure.suptitle(
        "All attention heads (red squares are correct induction source cells)",
        fontsize=15,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_head_scores(
    induction: list[list[float]],
    previous: list[list[float]],
    output_path: Path,
) -> None:
    _prepare_path(output_path)
    n_layers = len(induction)
    n_heads = len(induction[0])
    labels = [f"L{layer}H{head}" for layer in range(n_layers) for head in range(n_heads)]
    induction_values = [
        induction[layer][head]
        for layer in range(n_layers)
        for head in range(n_heads)
    ]
    previous_values = [
        previous[layer][head]
        for layer in range(n_layers)
        for head in range(n_heads)
    ]
    x = np.arange(len(labels))
    width = 0.38

    figure, axis = plt.subplots(figsize=(max(9, len(labels) * 1.1), 5))
    axis.bar(
        x - width / 2,
        induction_values,
        width,
        color=COLORS["coral"],
        label="Induction/prefix-match score",
    )
    axis.bar(
        x + width / 2,
        previous_values,
        width,
        color=COLORS["gold"],
        label="Previous-token score",
    )
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean attention probability")
    axis.set_title("Mechanistic attention scores by head")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_ablation_results(
    rows: list[dict[str, object]],
    output_path: Path,
    *,
    vocabulary_chance: float,
    candidate_guess_baseline: float,
) -> None:
    _prepare_path(output_path)
    labels = [str(row["condition"]) for row in rows]
    accuracies = [float(row["accuracy"]) for row in rows]
    colors = [
        COLORS["teal"] if label == "full_model" else COLORS["coral"]
        if "induction" in label
        else COLORS["blue"]
        for label in labels
    ]
    figure, axis = plt.subplots(figsize=(max(9, len(labels) * 1.25), 5.5))
    bars = axis.bar(np.arange(len(labels)), accuracies, color=colors)
    axis.set_xticks(np.arange(len(labels)), labels, rotation=30, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Task accuracy")
    axis.set_title("Causal head ablation results")
    axis.axhline(
        vocabulary_chance,
        color=COLORS["gray"],
        linestyle="--",
        label="Vocabulary chance",
    )
    axis.axhline(
        candidate_guess_baseline,
        color=COLORS["gold"],
        linestyle=":",
        label="4-candidate guess",
    )
    axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_architecture_comparison(
    rows: list[dict[str, object]],
    output_path: Path,
    *,
    candidate_guess_baseline: float,
) -> None:
    _prepare_path(output_path)
    labels = [str(row["model"]) for row in rows]
    accuracies = [float(row["accuracy"]) for row in rows]
    max_induction = [float(row["max_induction_score"]) for row in rows]
    x = np.arange(len(labels))
    width = 0.36

    figure, axis = plt.subplots(figsize=(8, 5))
    bars_a = axis.bar(
        x - width / 2,
        accuracies,
        width,
        label="Task accuracy",
        color=COLORS["teal"],
    )
    bars_i = axis.bar(
        x + width / 2,
        max_induction,
        width,
        label="Best induction score",
        color=COLORS["coral"],
    )
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("One-layer versus two-layer transformer")
    axis.axhline(
        candidate_guess_baseline,
        color=COLORS["gray"],
        linestyle=":",
        label="4-candidate guess",
    )
    axis.bar_label(bars_a, fmt="%.3f", padding=3)
    axis.bar_label(bars_i, fmt="%.3f", padding=3)
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
