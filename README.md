# Induction Heads: A Causal Small-Transformer Reproduction

This project trains a two-layer, attention-only PyTorch transformer from random
initialization and tests whether it learns the canonical induction circuit:

```text
[A][B] ... [A] -> [B]
```

The final model is tested with attention scoring, zero ablation, a one-layer
architectural control, a K-composition diagnostic, and a disjoint-token OOD
split. The main result is positive, but the control-head specificity and OOD
results are deliberately reported as mixed rather than oversold.

Measured seed-42 results:

| Model | Accuracy | Loss | Best induction score | Best layer-0 previous-token score |
|---|---:|---:|---:|---:|
| 1 layer | 25.62% | 1.7964 | 0.216 | 0.094 |
| 2 layers | 99.98% | 0.0012 | 0.946 | 0.988 |

The complete explanation, derivations, evidence, limitations, interview
questions, and expected output ranges are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Quick Start

Create a local environment and install the project:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Then run the tests or reproduce the full experiment:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m induction_heads.cli run-all `
  --steps 700 --warmup-steps 250 --batch-size 256 `
  --eval-interval 25 --eval-batches 2 `
  --learning-rate 0.003 --seed 42 --device cpu
```

Run individual analyses without retraining:

```powershell
.\.venv\Scripts\python.exe -m induction_heads.cli visualize `
  --checkpoint artifacts\checkpoints\two_layer.pt

.\.venv\Scripts\python.exe -m induction_heads.cli ablate `
  --checkpoint artifacts\checkpoints\two_layer.pt

.\.venv\Scripts\python.exe -m induction_heads.cli compare `
  --one-layer artifacts\checkpoints\one_layer.pt `
  --two-layer artifacts\checkpoints\two_layer.pt

.\.venv\Scripts\python.exe -m induction_heads.cli ood `
  --checkpoint artifacts\checkpoints\two_layer.pt
```

## Repository Layout

```text
src/induction_heads/
  config.py       Experiment, task, and model configuration
  data.py         Repeated-sequence curriculum and associative-recall task
  model.py        Instrumented attention-only transformer
  metrics.py      Behavioral, head-pattern, and phase-change metrics
  plots.py        Reproducible static figures
  experiment.py   Training, evaluation, ablation, OOD, and comparison
  cli.py          Command-line entry point
tests/            Unit tests for data semantics, causality, and metrics
artifacts/
  checkpoints/    Final seed-42 model states
  metrics/        JSON/CSV evidence
  plots/          Training, attention, ablation, and comparison figures
```

Primary sources:

- [Elhage et al. (2021), A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [Olsson et al. (2022), In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
