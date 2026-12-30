"""Recompute every reported metric from saved checkpoints and check it against hashes.

    .venv\\Scripts\\python.exe scripts\\verify.py              # run everything
    .venv\\Scripts\\python.exe scripts\\verify.py recompute    # one check by name
    .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest

The claims in this project are ablation claims — "zeroing this head costs 74
accuracy points" — and such a claim is only as good as the reproducibility of
the evaluation behind it. Every analysis here draws its evaluation batch from an
explicitly seeded generator with a fixed per-analysis offset, so the numbers in
artifacts/metrics/ are a deterministic function of the checkpoints. This script
re-derives them, including every ablation, and compares them.

Another CPU or PyTorch build can round differently in the last digits. Losses and
scores may therefore differ by 1e-5; accuracies are counts of examples and may
differ by at most two examples.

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

import csv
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
    "artifacts/metrics/two_layer_ablation_triples.json",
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
    data = path.read_bytes()
    if path.suffix != ".pt":  # text: ignore Git's line-ending conversion
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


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


def _close(key: str, left: object, right: object) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_close(key, a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_close(k, left[k], right[k]) for k in left)
    if isinstance(left, float) or isinstance(right, float):
        tolerance = 2 / 16_384 + 1e-9 if "accuracy" in key else 1e-5
        return abs(left - right) <= tolerance
    return left == right


def _compare(label: str, recomputed: dict, stored: dict, keys: tuple[str, ...]) -> bool:
    ok = True
    for key in keys:
        if not _close(key, recomputed[key], stored[key]):
            print(f"  [FAIL] {label}.{key}")
            print(f"      recomputed {recomputed[key]!r}")
            print(f"      stored     {stored[key]!r}")
            ok = False
    if ok:
        print(f"  [ok] {label}: {', '.join(keys)} reproduce")
    return ok


def check_recompute() -> bool:
    """Re-run the four analyses from the checkpoints and compare bit-for-bit.

    Each analysis uses a distinct seed_offset and batch count; those constants
    are duplicated here on purpose, so that a change to them in experiment.py
    shows up as a verification failure rather than passing silently."""
    _hdr("CHECK: recompute analyses from artifacts/checkpoints/")
    from induction_heads.experiment import (
        composition_proxies,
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
    proxies = composition_proxies(two)
    if not _close("composition", proxies, stored["composition_proxies"]):
        print("  [FAIL] two_layer_heads.composition_proxies")
        ok = False
    else:
        print(f"  [ok] two_layer_heads.composition_proxies: {len(proxies)} head pairs reproduce")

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
         "max_previous_token_score", "control_heads"),
    )

    # Every ablation row: run the intervention again. The heads are read from the
    # row's own label, so a label that does not match its numbers fails here.
    before = ok
    for row in stored["rows"]:
        ablations: dict[int, list[int]] = {}
        if row["ablated_heads"] != "none":
            for name in row["ablated_heads"].split(","):
                layer, head = name[1:].split("H")
                ablations.setdefault(int(layer), []).append(int(head))
        metrics = evaluate(
            two, two_config, split="train", n_batches=64, seed_offset=50_000, ablations=ablations,
        )
        derived = {
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
            "loss_increase": metrics["loss"] - ablation_eval["loss"],
            "accuracy_drop": ablation_eval["accuracy"] - metrics["accuracy"],
        }
        if "max_induction_score_after_ablation" in row:
            derived["max_induction_score_after_ablation"] = max(max(x) for x in metrics["induction_scores"])
        for key, value in derived.items():
            if not _close(key, value, row[key]):
                print(f"  [FAIL] ablation {row['condition']}.{key}: recomputed {value!r}, stored {row[key]!r}")
                ok = False
    if ok and before:
        print(f"  [ok] all {len(stored['rows'])} ablation rows reproduce by running the ablation again")

    with open(METRICS / "two_layer_ablation.csv", newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    same = len(csv_rows) == len(stored["rows"]) and all(
        text == str(row.get(key, "")) for csv_row, row in zip(csv_rows, stored["rows"]) for key, text in csv_row.items()
    )
    print(f"  [{'ok' if same else 'FAIL'}] two_layer_ablation.csv holds the same values as the JSON")
    ok &= same

    from all_triples import measure

    triples = _load("two_layer_ablation_triples.json")
    if not _close("triples", measure(), triples):
        print("  [FAIL] two_layer_ablation_triples.json")
        ok = False
    else:
        print(f"  [ok] two_layer_ablation_triples: all {len(triples['rows'])} sets of three heads reproduce")

    # --- out-of-distribution split (offset 60_000) ---
    stored = _load("two_layer_ood.json")
    ood_train = evaluate(
        two, two_config, split="train",
        n_batches=max(two_config.eval_batches, 64), seed_offset=60_000,
        task_kind="associative",
    )
    ok &= _compare("two_layer_ood.train_metrics", ood_train, stored["train_metrics"],
                   ("loss", "accuracy", "n_examples", "induction_scores"))
    ood_eval = evaluate(
        two, two_config, split="ood",
        n_batches=max(two_config.eval_batches, 64), seed_offset=60_000,
        task_kind="associative",
    )
    ok &= _compare("two_layer_ood.ood_metrics", ood_eval, stored["ood_metrics"],
                   ("loss", "accuracy", "n_examples", "induction_scores", "previous_token_scores"))
    if stored["positive_generalization"] is not (stored["ood_metrics"]["accuracy"] >= 0.80):
        print("  [FAIL] two_layer_ood.positive_generalization disagrees with its own criterion")
        ok = False
    else:
        print(f"  [ok] two_layer_ood.positive_generalization={stored['positive_generalization']} "
              f"matches the declared >=0.80 rule (measured {stored['ood_metrics']['accuracy']:.4f})")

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


def _expected_statements() -> dict[str, list[str]]:
    """Table rows and sentences each document must contain, built from the artifacts."""
    comparison = _load("architecture_comparison.json")["rows"]
    rows = {r["condition"]: r for r in _load("two_layer_ablation.json")["rows"]}
    ood = _load("two_layer_ood.json")
    triples = _load("two_layer_ablation_triples.json")
    history = {r["step"]: r for r in _load("two_layer_history.json")}
    heads = _load("two_layer_heads.json")

    def pct(value: float) -> str:
        return f"{value * 100:.2f}%"

    def drop(condition: str) -> str:
        return f"−{rows[condition]['accuracy_drop'] * 100:.2f} points"

    single = [r for name, r in rows.items() if name.startswith("induction_")]
    low, high = min(r["accuracy"] for r in single), max(r["accuracy"] for r in single)
    small, large = min(r["accuracy_drop"] for r in single), max(r["accuracy_drop"] for r in single)
    by_layer = {k: [r["accuracy"] * 100 for r in triples["rows"] if r["layer"] == k] for k in (0, 1)}
    partner = rows["previous_token_partner_L0H1"]
    readme = [
        *(f"{pct(r['accuracy'])} | {r['loss']:.4f} | {r['max_induction_score']:.3f} | "
          f"{r['max_layer0_previous_token_score']:.3f} |" for r in comparison),
        f"| none | {pct(rows['full_model']['accuracy'])} | |",
        f"| {pct(rows['all_induction_heads']['accuracy'])} | {drop('all_induction_heads')} |",
        f"| 3 induction heads (L1H0, H1, H2) | {pct(rows['matched_induction_heads']['accuracy'])} | {drop('matched_induction_heads')} |",
        f"| 3 control heads (L0H0, H2, H3) | {pct(rows['all_control_heads']['accuracy'])} | {drop('all_control_heads')} |",
        f"| {low * 100:.2f}–{pct(high)} | −{small * 100:.2f} to −{large * 100:.2f} points |",
        f"| previous-token head L0H1 | {pct(partner['accuracy'])} | {drop('previous_token_partner_L0H1')} |",
        f"layer-1 heads leave {min(by_layer[1]):.0f}–{max(by_layer[1]):.0f}% accuracy",
        f"four sets in layer 0 leave {min(by_layer[0]):.0f}–{max(by_layer[0]):.0f}%",
        f"query token in {triples['layer_1_silent']['answers_with_the_query_token'] * 100:.0f}% of cases",
        f"{rows['full_model']['max_induction_score_after_ablation']:.3f} to {partner['max_induction_score_after_ablation']:.3f}",
        f"accuracy is {pct(ood['ood_metrics']['accuracy'])} (chance is {ood['chance_accuracy'] * 100:.3f}%)",
        f"{history[250]['repeated_validation_accuracy'] * 100:.1f}% at step 250, "
        f"{history[700]['repeated_validation_accuracy'] * 100:.1f}% at the end",
    ]
    architecture = [
        *(f"{r['accuracy'] * 100:.2f}% | {r['loss']:.4f}" for r in rows.values()),
        *(f"{r['accuracy_drop'] * 100:.2f} points" for r in rows.values()),
        *(f"| L{r['layer']}" + ",".join(f"H{h}" for h in r["heads"]) + f" | {pct(r['accuracy'])} |" for r in triples["rows"]),
        *(f"| L{layer}H{head} | {score:.4f} | {heads['evaluation']['previous_token_scores'][layer][head]:.4f} |"
          for layer, scores in enumerate(heads["evaluation"]["induction_scores"]) for head, score in enumerate(scores)),
        f"rose from {pct(history[375]['validation_accuracy'])} at step 375 to {pct(history[475]['validation_accuracy'])} at step 475",
        f"| {pct(ood['ood_metrics']['accuracy'])} | {ood['ood_metrics']['loss']:.4f} |",
    ]
    return {"README.md": readme, "ARCHITECTURE.md": architecture}


def check_docs() -> bool:
    """Table rows and sentences in the write-up are what the artifacts say."""
    _hdr("CHECK: README.md / ARCHITECTURE.md against artifacts")
    ok = True
    for name, statements in _expected_statements().items():
        text = " ".join((ROOT / name).read_text(encoding="utf-8").replace("**", "").split())
        missing = [x for x in statements if x not in text]
        for statement in missing:
            print(f"  [FAIL] {name} does not contain: {statement}")
        ok &= not missing
        if not missing:
            print(f"  [ok] {name}: {len(statements)} rows and statements match")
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
