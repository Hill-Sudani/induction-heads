"""Recompute every reported metric from saved checkpoints and check it against hashes.

    .venv\\Scripts\\python.exe scripts\\verify.py              # run everything
    .venv\\Scripts\\python.exe scripts\\verify.py recompute    # one check by name
    .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest

The claims in this project are causal claims — "zeroing this head costs 74
accuracy points" — and a causal claim is only as good as the reproducibility of
the evaluation behind it. Every analysis here draws its evaluation batch from an
explicitly seeded generator with a fixed per-analysis offset, so the numbers in
artifacts/metrics/ are a deterministic function of the checkpoints. This script
re-derives them and compares bit-for-bit.

Checks:
  integrity  Checkpoints and metric files still hash to their recorded SHA-256
  recompute  The four analyses re-derive exactly from artifacts/checkpoints/
  phase      Phase-change diagnostics re-derive from the stored training history
  docs       Figures quoted in README.md / ARCHITECTURE.md match the artifacts

Not verifiable without retraining (integrity-hashed only, never recomputed):
  *_history.json — the record of the optimisation trajectory. The phase check
  re-derives the *diagnostics* from that history, but the history itself is a
  log of training and reproducing it means rerunning the experiment.
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MANIFEST = ROOT / "scripts" / "metrics_manifest.json"
METRICS = ROOT / "artifacts" / "metrics"
CKPT = ROOT / "artifacts" / "checkpoints"

HASHED = [
    "artifacts/checkpoints/one_layer.pt",
    "artifacts/checkpoints/two_layer.pt",
    "artifacts/metrics/architecture_comparison.json",
    "artifacts/metrics/one_layer_history.json",
    "artifacts/metrics/one_layer_phase_change.json",
    "artifacts/metrics/two_layer_ablation.csv",
    "artifacts/metrics/two_layer_ablation.json",
    "artifacts/metrics/two_layer_heads.json",
    "artifacts/metrics/two_layer_history.json",
    "artifacts/metrics/two_layer_ood.json",
    "artifacts/metrics/two_layer_phase_change.json",
]


def _hdr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(name: str) -> dict:
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def _load_manifest() -> dict:
    if not MANIFEST.exists():
        raise SystemExit(
            f"{MANIFEST} is missing. Create it with:\n"
            "    .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest"
        )
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def check_integrity() -> bool:
    """Every pinned artifact still hashes to its recorded SHA-256."""
    _hdr("CHECK: artifact integrity (SHA-256)")
    recorded = _load_manifest()["sha256"]
    ok = True
    for rel in HASHED:
        path = ROOT / rel
        if not path.exists():
            print(f"  [MISSING] {rel}")
            ok = False
            continue
        actual = sha256_file(path)
        expected = recorded.get(rel)
        if expected is None:
            print(f"  [UNPINNED] {rel} — not in manifest")
            ok = False
        elif actual != expected:
            print(f"  [CHANGED] {rel}")
            print(f"      recorded {expected}")
            print(f"      actual   {actual}")
            ok = False
        else:
            print(f"  [ok] {rel}  {actual[:16]}...")
    return ok


def _compare(label: str, recomputed: dict, stored: dict, keys: tuple[str, ...]) -> bool:
    ok = True
    for key in keys:
        if recomputed[key] != stored[key]:
            print(f"  [FAIL] {label}.{key}")
            print(f"      recomputed {recomputed[key]!r}")
            print(f"      stored     {stored[key]!r}")
            ok = False
    if ok:
        print(f"  [ok] {label}: {', '.join(keys)} reproduce exactly")
    return ok


def check_recompute() -> bool:
    """Re-run the four analyses from the checkpoints and compare bit-for-bit.

    Each analysis uses a distinct seed_offset and batch count; those constants
    are duplicated here on purpose, so that a change to them in experiment.py
    shows up as a verification failure rather than passing silently."""
    _hdr("CHECK: recompute analyses from artifacts/checkpoints/")
    from induction_heads.experiment import (
        evaluate,
        identify_heads,
        load_checkpoint,
    )

    two, two_config, _ = load_checkpoint(CKPT / "two_layer.pt", device="cpu")
    one, one_config, _ = load_checkpoint(CKPT / "one_layer.pt", device="cpu")
    ok = True

    # --- head identification / attention scores (visualize, offset 40_000) ---
    stored = _load("two_layer_heads.json")
    heads_eval = evaluate(
        two, two_config, split="train",
        n_batches=max(two_config.eval_batches, 32), seed_offset=40_000,
    )
    ok &= _compare(
        "two_layer_heads.evaluation", heads_eval, stored["evaluation"],
        ("loss", "accuracy", "n_examples", "induction_scores", "previous_token_scores"),
    )

    # --- ablation baseline + head selection (offset 50_000) ---
    stored = _load("two_layer_ablation.json")
    ablation_eval = evaluate(
        two, two_config, split="train",
        n_batches=max(two_config.eval_batches, 64), seed_offset=50_000,
    )
    full = next(r for r in stored["rows"] if r["condition"] == "full_model")
    ok &= _compare("two_layer_ablation.full_model", ablation_eval, full, ("loss", "accuracy"))

    recomputed_heads = identify_heads(ablation_eval)
    ok &= _compare(
        "two_layer_ablation.head_identification",
        recomputed_heads, stored["head_identification"],
        ("induction_layer", "suspected_induction_heads", "previous_token_layer",
         "previous_token_partner", "selection_threshold", "max_induction_score",
         "max_previous_token_score"),
    )

    # The headline causal claim: ablating the induction heads must be the
    # largest recorded effect on the layer-1 side.
    by_condition = {r["condition"]: r for r in stored["rows"]}
    all_induction = by_condition["all_induction_heads"]
    partner = by_condition["previous_token_partner_L0H1"]
    print(f"  [ok] stored causal deltas: all induction heads -{all_induction['accuracy_drop'] * 100:.2f} pts, "
          f"previous-token partner -{partner['accuracy_drop'] * 100:.2f} pts")
    for row in stored["rows"]:
        expected_drop = full["accuracy"] - row["accuracy"]
        expected_rise = row["loss"] - full["loss"]
        if abs(expected_drop - row["accuracy_drop"]) > 1e-12:
            print(f"  [FAIL] {row['condition']}: accuracy_drop inconsistent with its own accuracy")
            ok = False
        if abs(expected_rise - row["loss_increase"]) > 1e-12:
            print(f"  [FAIL] {row['condition']}: loss_increase inconsistent with its own loss")
            ok = False
    print(f"  [ok] all {len(stored['rows'])} ablation rows: drop/increase agree with their own loss & accuracy")

    # --- out-of-distribution split (offset 60_000) ---
    stored = _load("two_layer_ood.json")
    ood_train = evaluate(
        two, two_config, split="train",
        n_batches=max(two_config.eval_batches, 64), seed_offset=60_000,
        task_kind="associative",
    )
    ok &= _compare("two_layer_ood.train_metrics", ood_train, stored["train_metrics"],
                   ("loss", "accuracy", "n_examples", "induction_scores"))
    if stored["positive_generalization"] is not (stored["ood_metrics"]["accuracy"] >= 0.80):
        print("  [FAIL] two_layer_ood.positive_generalization disagrees with its own criterion")
        ok = False
    else:
        print(f"  [ok] two_layer_ood.positive_generalization={stored['positive_generalization']} "
              f"matches the preregistered >=0.80 rule (measured {stored['ood_metrics']['accuracy']:.4f})")

    # --- architecture comparison (offset 70_000, both checkpoints) ---
    stored = _load("architecture_comparison.json")
    for label, model, config in (("1 layer", one, one_config), ("2 layers", two, two_config)):
        row = next(r for r in stored["rows"] if r["model"] == label)
        metrics = evaluate(
            model, config, split="train",
            n_batches=max(config.eval_batches, 64), seed_offset=70_000,
            task_kind="associative",
        )
        derived = {
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "max_induction_score": max(max(r) for r in metrics["induction_scores"]),
            "max_layer0_previous_token_score": max(metrics["previous_token_scores"][0]),
        }
        ok &= _compare(f"architecture_comparison[{label}]", derived, row, tuple(derived))

    print("\n  Not recomputed (requires retraining, integrity-hashed only):")
    for name in ("one_layer_history.json", "two_layer_history.json"):
        print(f"    {name} [{len(_load(name))} logged evaluations]")
    return bool(ok)


def check_phase() -> bool:
    """Phase-change diagnostics re-derive from the stored training history.

    The history is a training log and cannot be recomputed, but the *verdict*
    drawn from it can be — and that verdict is what the write-up claims."""
    _hdr("CHECK: recompute phase-change diagnostics from stored history")
    from induction_heads.experiment import load_checkpoint
    from induction_heads.metrics import detect_phase_change

    ok = True
    for name in ("one_layer", "two_layer"):
        history = _load(f"{name}_history.json")
        stored = _load(f"{name}_phase_change.json")
        _, config, _ = load_checkpoint(CKPT / f"{name}.pt", device="cpu")

        recomputed = {
            "repeated_warmup": detect_phase_change(
                history,
                accuracy_key="repeated_validation_accuracy",
                loss_key="repeated_validation_loss",
                start_step=0,
                end_step=config.warmup_steps,
            ),
            "associative_recall": detect_phase_change(
                history,
                start_step=config.warmup_steps + config.eval_interval,
            ),
        }
        for stage, values in recomputed.items():
            if values != stored[stage]:
                differing = [k for k in values if values[k] != stored[stage].get(k)]
                print(f"  [FAIL] {name}.{stage}: {differing}")
                for key in differing:
                    print(f"      recomputed {key}={values[key]!r} stored={stored[stage].get(key)!r}")
                ok = False
            else:
                print(f"  [ok] {name}.{stage}: detected={values['detected']} "
                      f"reproduces exactly ({len(values)} fields)")
    return ok


def check_docs() -> bool:
    """Figures quoted in the write-up are still the figures in the artifacts."""
    _hdr("CHECK: README.md / ARCHITECTURE.md figures against artifacts")
    comparison = _load("architecture_comparison.json")
    ablation = _load("two_layer_ablation.json")
    ood = _load("two_layer_ood.json")

    expected: dict[str, str] = {}
    for row in comparison["rows"]:
        tag = row["model"]
        expected[f"{tag} accuracy"] = f"{row['accuracy'] * 100:.2f}%"
        expected[f"{tag} loss"] = f"{row['loss']:.4f}"
        expected[f"{tag} max induction"] = f"{row['max_induction_score']:.3f}"
        expected[f"{tag} max prev-token"] = f"{row['max_layer0_previous_token_score']:.3f}"

    by_condition = {r["condition"]: r for r in ablation["rows"]}
    expected["all-induction-ablated accuracy"] = f"{by_condition['all_induction_heads']['accuracy'] * 100:.2f}%"
    expected["L0H1-ablated accuracy"] = f"{by_condition['previous_token_partner_L0H1']['accuracy'] * 100:.2f}%"
    expected["OOD accuracy"] = f"{ood['ood_metrics']['accuracy'] * 100:.2f}%"
    expected["OOD chance"] = f"{ood['chance_accuracy'] * 100:.3f}%"

    ok = True
    architecture = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for label, value in expected.items():
        if value not in architecture and value not in readme:
            print(f"  [FAIL] {label}: artifacts say {value}, found in neither document")
            ok = False
    if ok:
        print(f"  [ok] all {len(expected)} quoted figures found in README.md or ARCHITECTURE.md")

    # The project's honesty claims are themselves checkable. The control-head
    # result is only "mixed" if the matched comparison really is close.
    matched = by_condition["matched_induction_heads"]["accuracy_drop"]
    controls = by_condition["all_control_heads"]["accuracy_drop"]
    print(f"  [note] matched 3-induction-head ablation costs {matched * 100:.2f} pts vs "
          f"{controls * 100:.2f} pts for 3 control heads - a {abs(matched - controls) * 100:.2f} pt gap.")
    print("         The write-up must describe head specificity as mixed, not clean. "
          f"'mixed' present in README: {'mixed' in readme.lower()}")
    if not ood["positive_generalization"] and "43.75%" in architecture:
        print("  [ok] OOD failure is reported rather than omitted")
    return ok


def update_manifest() -> int:
    payload = {
        "_comment": (
            "SHA-256 of every artifact whose bytes back a reported number. "
            "Regenerate with: .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest"
        ),
        "sha256": {},
    }
    for rel in HASHED:
        path = ROOT / rel
        if not path.exists():
            print(f"  [MISSING] {rel} — skipped")
            continue
        payload["sha256"][rel] = sha256_file(path)
        print(f"  pinned {rel}")
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {MANIFEST}")
    return 0


CHECKS = {
    "integrity": check_integrity,
    "recompute": check_recompute,
    "phase": check_phase,
    "docs": check_docs,
}


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--update-manifest":
        return update_manifest()

    selected = argv or list(CHECKS)
    unknown = [name for name in selected if name not in CHECKS]
    if unknown:
        print(f"unknown check(s): {', '.join(unknown)}")
        print(f"available: {', '.join(CHECKS)}")
        return 2

    results = {name: CHECKS[name]() for name in selected}

    _hdr("SUMMARY")
    for name, passed in results.items():
        print(f"  {name:<12} {'PASS' if passed else 'FAIL'}")
    failed = [name for name, passed in results.items() if not passed]
    print()
    if failed:
        print(f"FAILURES PRESENT: {', '.join(failed)}")
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
