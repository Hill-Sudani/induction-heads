# Induction Heads: A Small-Transformer Reproduction with Ablation Tests

This project trains a two-layer, attention-only PyTorch transformer from random
initialization and tests whether it learns the canonical induction circuit:

```text
[A][B] ... [A] -> [B]
```

The final model is tested with attention scoring, zero ablation, a one-layer
architectural control, a K-composition diagnostic, and a disjoint-token OOD
split. The two-layer model learns the behavior and the one-layer model does not.
The ablations do **not** show that the induction heads matter more than other heads,
and the model does not generalize well to unseen tokens.

Measured seed-42 results:

| Model | Accuracy | Loss | Best induction score | Best layer-0 previous-token score |
|---|---:|---:|---:|---:|
| 1 layer | 25.62% | 1.7964 | 0.216 | 0.094 |
| 2 layers | 99.98% | 0.0012 | 0.946 | 0.988 |

### What the ablations show

Accuracy on 16,384 held-out examples when heads are switched off (zeroed):

| Heads removed | Accuracy | Change |
|---|---:|---:|
| none | 99.98% | |
| all 4 layer-1 heads (all are induction heads) | 0.09% | −99.89 points |
| 3 induction heads (L1H0, H1, H2) | 65.81% | −34.17 points |
| 3 control heads (L0H0, H2, H3) | 66.90% | −33.08 points |
| any single induction head | 99.01–99.68% | −0.30 to −0.98 points |
| previous-token head L0H1 | 25.45% | −74.54 points |

- **Removing three induction heads did about as much damage as removing three control
  heads** (34 against 33 points). This experiment therefore gives no evidence that the
  induction heads are special.
- The controls are weak ones: they sit in the other layer, because all four layer-1
  heads became induction heads and none was left to compare with. The pick also
  matters. The four possible sets of three layer-1 heads leave 64–79% accuracy, the
  four sets in layer 0 leave 13–67%.
- Removing all four heads silences the whole second layer. The model then repeats the
  query token in 97% of cases, which is why accuracy falls below the 3.125% chance
  level. It shows that the second layer is needed, not which heads in it.
- The clearest single result is L0H1: without it, the best induction score falls from
  0.945 to 0.211 and accuracy to that of a one-layer model. That is what the proposed
  two-step circuit predicts.

### Other limits

- One training seed (42) and one small synthetic task.
- On 32 tokens never seen in training, accuracy is 43.75% (chance is 3.125%), below the
  80% threshold set for calling it generalization.
- Training starts with exact repeated sequences and then switches to recall. The final
  model partly forgets the first task: 85.6% at step 250, 47.2% at the end.

A better test would use several seeds, a task that leaves some layer-1 heads free to
serve as same-layer controls, replacing head outputs with those from other examples
instead of zeros, and patching only the path from L0H1 to the layer-1 keys.

The complete explanation, derivations, evidence, limitations, interview
questions, and expected output ranges are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Quick Start

Create a local environment and install the project:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Then run the tests, recompute the reported numbers, or reproduce the full experiment:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\verify.py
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
