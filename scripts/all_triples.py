"""Zero every set of three heads in each layer, on the examples used by the ablation report.

    .venv\\Scripts\\python.exe scripts\\all_triples.py

The ablation report compares one set of three layer-1 heads with one set of three
layer-0 heads. Both sets were picked by a rule, and other picks give other answers.
This script measures all eight sets, and also what the model answers once layer 1
is silent. Writes artifacts/metrics/two_layer_ablation_triples.json.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUTPUT = ROOT / "artifacts" / "metrics" / "two_layer_ablation_triples.json"


def measure() -> dict:
    from induction_heads.data import allowed_output_mask, generate_batch
    from induction_heads.experiment import evaluate, load_checkpoint

    model, config, _ = load_checkpoint(
        ROOT / "artifacts" / "checkpoints" / "two_layer.pt", device="cpu"
    )
    rows = []
    for layer in (0, 1):
        for heads in itertools.combinations(range(config.model.n_heads), 3):
            result = evaluate(
                model, config, split="train", n_batches=64, seed_offset=50_000,
                ablations={layer: list(heads)}, collect_attention_scores=False,
            )
            rows.append({"layer": layer, "heads": list(heads), "accuracy": result["accuracy"]})

    generator = torch.Generator().manual_seed(7)
    batch = generate_batch(
        config.task, 4096, split="train", task_kind="associative", generator=generator
    )
    with torch.inference_mode():
        logits = model(batch.inputs, ablations={1: list(range(config.model.n_heads))}).logits
    row, position = batch.loss_mask.nonzero(as_tuple=True)
    allowed = allowed_output_mask(config.task, "train")
    answers = logits[row, position].masked_fill(~allowed, float("-inf")).argmax(-1)
    echoed = (answers == batch.inputs[row, position]).float().mean().item()
    return {
        "n_examples": 64 * config.batch_size,
        "rows": rows,
        "layer_1_silent": {"n_examples": 4096, "answers_with_the_query_token": echoed},
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(measure(), indent=2) + "\n", encoding="utf-8")
    print(OUTPUT.read_text(encoding="utf-8"))
