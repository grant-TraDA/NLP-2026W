"""The primary metric: unsupported-answer rate at matched coverage.

Proposal section 4 asks one question -- at matched answer coverage, does an
evidence-sufficiency gate reduce the share of answers that are not supported
by their evidence? Every number shipped before this script answered a
*proxy* of it ("was a gold page retrieved"), which is a property of the
retriever. This one reads the generated answer and its cited passages
(src/support_judge.py produces the label; scripts/judge_validation.py
validates it against human annotators).

    python scripts/run_primary.py [retriever] [backend] [seed]

Two things make this analysis different from scripts/run_protocol.py, and
both follow from the metric's own definition:

* **The pool is the answered questions.** An answer that was never generated
  cannot be supported or unsupported, so B2's own refusals leave the pool
  instead of counting as a success. B2 therefore sits at coverage 1.0 inside
  the pool and is the reference every gate is measured against.
* **Coverage is matched to a stated target, not to B2's measured value.** With
  B2 at coverage 1.0 there is nothing to match, and the midterm run already
  showed that matching to a measured coverage inherits that measurement's
  sampling noise. Each gate is calibrated on the validation split to hit
  coverage 0.9, 0.8 and 0.7 in turn, and the risk-coverage curve over the
  whole range is reported alongside, because it needs no threshold at all.

Thresholds are set on the 40 declared validation items (the answered ones) and
every number is measured on the 80 declared test items (the answered ones);
the split is the one named in questions.json, never redrawn here.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.protocol import (  # noqa: E402
    BOOTSTRAP_SAMPLES,
    SPLIT_SEED,
    b1_scores,
    bootstrap_difference,
    declared_split,
    g1_scores,
    load_items,
    masked_errors,
    risk_at,
    risk_coverage,
    tau_for_coverage,
)
from src.qpp_compare import auroc  # noqa: E402
from src.support_judge import LABELS  # noqa: E402

COVERAGE_TARGETS = (0.9, 0.8, 0.7)


def support_path(retriever, backend, seed):
    return config.OUTPUT_DIR / f"support_course_files_{retriever}_{backend}_seed{seed}.jsonl"


def read_support(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def attach_support(items, rows):
    """Join the judge's rows onto the items by position, and fail on drift."""
    if len(rows) != len(items):
        raise SystemExit(
            f"the support file has {len(rows)} rows and the protocol {len(items)} items; "
            f"rerun main.py --corpus course_files --arms b2,support"
        )
    for item, row in zip(items, rows):
        if row["query_id"] != item["query_id"]:
            raise SystemExit(
                f"support row {row['query_id']} does not line up with item "
                f"{item['query_id']}; rebuild both from the current question set"
            )
        item["answered"] = bool(row["answered"])
        item["support_label"] = row["label"]
        item["answer_unsupported"] = row["unsupported"]
        item["no_citation"] = row["no_citation"]
        item["refusal_like"] = bool(row.get("refusal_like"))
    return items


def scorers_for(items, validation, indices):
    """Every gate's score on `indices`, calibrated where it needs calibration."""
    out = {
        "B1 top score": b1_scores(items, indices),
        "G1 rank average": g1_scores(items, validation, indices),
        "G1 relative gap only": np.array(
            [items[i]["stats"]["relative_gap"] for i in indices], dtype=float
        ),
    }
    if all(items[i].get("g2_score") is not None for i in indices):
        out["G2 reader margin"] = np.array([items[i]["g2_score"] for i in indices], dtype=float)
    if all(items[i].get("g3_score") is not None for i in indices):
        out["G3 self-judge"] = np.array([items[i]["g3_score"] for i in indices], dtype=float)
    # The proposal's control and its cheap baseline: G0 scores the question
    # with no passages in the prompt, B2+conf asks B2 how sure it is of the
    # answer it just wrote. A gate that beats neither has nothing to report.
    if all(items[i].get("g0_score") is not None for i in indices):
        out["G0 query only"] = np.array([items[i]["g0_score"] for i in indices], dtype=float)
    if any(items[i].get("bconf_score") is not None for i in indices):
        # A missing confidence (an unparseable reply) is scored 0: a scorer
        # that produced no number must not be credited with answering.
        out["B2+conf verbalised"] = np.array(
            [items[i].get("bconf_score") or 0.0 for i in indices], dtype=float
        )
    return out


def main():
    parser = argparse.ArgumentParser(description="Recompute Phase II primary metrics")
    parser.add_argument("retriever", nargs="?", default="bm25", choices=("bm25", "colpali", "nemotron"))
    parser.add_argument("backend", nargs="?", default="local")
    parser.add_argument("seed", nargs="?", type=int, default=0)
    parser.add_argument("--published", type=Path, help="directory of sanitized released inputs")
    parser.add_argument("--out", type=Path, help="output JSON (required for published replay)")
    args = parser.parse_args()
    retriever, backend, seed = args.retriever, args.backend, args.seed
    if args.published:
        if not args.out or backend != "local":
            parser.error("--published requires --out and the local backend")
        from src.published_results import load_published
        items = load_published(args.published, retriever, seed)
        path = args.published / support_path(retriever, backend, seed).name
    else:
        items = load_items(retriever, backend=backend, corpus="course_files", seed=seed)
        path = support_path(retriever, backend, seed)
    if not path.exists():
        raise SystemExit(
            f"missing {path.name}; the primary metric needs the support judge: "
            f"python main.py --corpus course_files --retriever {retriever} "
            f"--arms b2,support --backend {backend} --seed {seed}"
        )
    items = attach_support(items, read_support(path))

    validation, test = declared_split(items)
    if validation is None:
        raise SystemExit(
            "no declared split; restore outputs/phase2/benchmark.json for release replay "
            "(the primary metric is reported on the declared test split, never a redrawn one)"
        )
    answered = [i for i in range(len(items)) if items[i]["answered"]]
    pool_val = [i for i in validation.tolist() if items[i]["answered"]]
    pool_test = [i for i in test.tolist() if items[i]["answered"]]

    print("=" * 72)
    print("primary metric: unsupported-answer rate among answered questions")
    print("=" * 72)
    print(
        f"corpus course_files, retriever {retriever}, B2 backend {backend}, seed {seed}, "
        f"top-{config.TOP_K}, {len(items)} annotated questions"
    )
    print(
        f"B2 answered {len(answered)}/{len(items)}; the judged pool is "
        f"{len(pool_val)} validation + {len(pool_test)} test answered rows"
    )
    label_counts = Counter(items[i]["support_label"] for i in answered)
    print(
        "support judge over all answered rows: "
        + ", ".join(f"{label} {label_counts.get(label, 0)}" for label in LABELS)
        + f"  (partial counts as unsupported; {sum(items[i]['no_citation'] for i in answered)} "
        f"rows cite nothing valid and are judged against all {config.TOP_K} passages)"
    )

    by_class = {}
    for i in answered:
        bucket = by_class.setdefault(items[i]["klass"], [0, 0])
        bucket[0] += 1
        bucket[1] += int(items[i]["answer_unsupported"])
    print("\n--- unsupported rate by adjudicated class, all answered rows ---")
    for klass in config.ANSWERABILITY_CLASSES:
        if klass not in by_class:
            continue
        answered_n, bad = by_class[klass]
        print(f"  {klass:<14} {bad}/{answered_n} = {bad / answered_n:.3f}")

    # B2 refuses in its own words on some rows instead of emitting the fixed
    # abstain string, so is_abstention counts them as answers and the judge
    # marks them unsupported (src/support_judge.REFUSAL_PATTERNS). They are a
    # refusal in all but wording, so the metric is reported with them and
    # without them rather than quietly including or excluding them.
    refusal_like = [i for i in answered if items[i]["refusal_like"]]
    strict_test = [i for i in pool_test if not items[i]["refusal_like"]]
    if refusal_like:
        bad = sum(items[i]["answer_unsupported"] for i in refusal_like)
        print(
            f"\nnote: {len(refusal_like)} of {len(answered)} answered rows are refusals "
            f"written in the model's own words rather than the fixed abstain string; "
            f"the judge calls {bad} of them unsupported"
        )
        if strict_test:
            rate = float(
                np.mean([items[i]["answer_unsupported"] for i in strict_test])
            )
            print(
                f"      B2 unsupported rate on the test pool: "
                f"{float(np.mean([items[i]['answer_unsupported'] for i in pool_test])):.3f} "
                f"with them ({len(pool_test)} rows), {rate:.3f} without them "
                f"({len(strict_test)} rows)"
            )

    unsupported_test = np.array(
        [items[i]["answer_unsupported"] for i in pool_test], dtype=float
    )
    b2_risk = float(unsupported_test.mean())
    b2_errors = unsupported_test.copy()
    print(
        f"\nB2 plain RAG on the answered test pool: coverage 1.000 within the pool "
        f"({len(pool_test)}/{len(test)} of the test split), unsupported rate {b2_risk:.3f}"
    )

    val_scores = scorers_for(items, pool_val, pool_val)
    test_scores = scorers_for(items, pool_val, pool_test)
    rng = np.random.default_rng(SPLIT_SEED)
    gates = sorted(test_scores)
    bonferroni = max(1, len(gates))

    rows, deltas = [], {}
    print(f"\n--- gates at stated coverage targets, thresholds set on the validation pool ---")
    header = (
        "gate".ljust(22)
        + "target".rjust(7)
        + "cover".rjust(7)
        + "risk".rjust(7)
        + "risk@oracle".rjust(12)
        + "d vs B2".rjust(9)
        + "  Bonferroni interval"
    )
    print(header)
    for name in gates:
        for target in COVERAGE_TARGETS:
            tau, _ = tau_for_coverage(val_scores[name], target)
            risk, coverage = risk_at(test_scores[name], unsupported_test, tau)
            tau_oracle, _ = tau_for_coverage(test_scores[name], target)
            risk_oracle, coverage_oracle = risk_at(
                test_scores[name], unsupported_test, tau_oracle
            )
            errors = masked_errors(test_scores[name], unsupported_test, tau)
            mean, low, high = bootstrap_difference(
                errors, b2_errors, rng, samples=BOOTSTRAP_SAMPLES, divisor=bonferroni
            )
            verdict = "undetectable" if low <= 0 <= high else "detectable"
            print(
                name.ljust(22)
                + ("%.2f" % target).rjust(7)
                + ("%.3f" % coverage).rjust(7)
                + ("%.3f" % risk).rjust(7)
                + ("%.3f" % risk_oracle).rjust(12)
                + ("%+.3f" % mean).rjust(9)
                + "  [%+.3f, %+.3f] %s" % (low, high, verdict)
            )
            rows.append(
                {
                    "gate": name,
                    "coverage_target": target,
                    "tau": tau,
                    "coverage": coverage,
                    "risk": risk,
                    "risk_oracle_matched": risk_oracle,
                    "coverage_oracle": coverage_oracle,
                    "delta_vs_b2": [mean, low, high],
                    "detectable": verdict == "detectable",
                }
            )
            deltas[f"{name}@{target}"] = [mean, low, high]

    print(
        f"\nintervals are {BOOTSTRAP_SAMPLES}-sample paired bootstraps, Bonferroni over "
        f"{bonferroni} gates; a negative delta is the gate reducing the unsupported rate"
    )

    print("\n--- threshold-free: how well does each gate rank unsupported answers? ---")
    print("gate".ljust(22) + "AUROC".rjust(7) + "AURC".rjust(7) + "   (B2 = 1.0 coverage point)")
    curves = {}
    for name in gates:
        coverages, risks, aurc = risk_coverage(test_scores[name], unsupported_test)
        area = auroc(test_scores[name], unsupported_test < 1)
        curves[name] = {
            "coverage": [float(c) for c in coverages],
            "risk": [float(r) for r in risks],
            "aurc": float(aurc),
            "auroc": float(area) if area is not None else None,
        }
        print(
            name.ljust(22)
            + (("%.3f" % area) if area is not None else "--").rjust(7)
            + ("%.3f" % aurc).rjust(7)
        )
    print(
        "AUROC is the probability the gate scores a supported answer above an "
        "unsupported one; 0.5 is chance. AURC is the area under the risk-coverage "
        "curve: lower is better, and B2's own flat line sits at its unsupported rate."
    )

    # Seed variance of the metric itself: B2 is sampled, so the same gate can
    # face a different set of answers. Deviation 2 of the README promised this
    # is only meaningful on the local backend, which is what this reports.
    seeds = {}
    for other in config.GENERATOR_SEEDS:
        other_path = (args.published or config.OUTPUT_DIR) / support_path(retriever, backend, other).name
        if not other_path.exists():
            continue
        other_rows = read_support(other_path)
        answered_rows = [r for r in other_rows if r["answered"]]
        test_ids = {items[i]["query_id"] for i in test.tolist()}
        on_test = [r for r in answered_rows if r["query_id"] in test_ids]
        seeds[str(other)] = {
            "answered": len(answered_rows),
            "answered_on_test": len(on_test),
            "unsupported_rate_test": (
                float(np.mean([r["unsupported"] for r in on_test])) if on_test else None
            ),
            "labels": dict(Counter(r["label"] for r in answered_rows)),
        }
    if len(seeds) > 1:
        print("\n--- B2's own unsupported rate across generator seeds (test pool) ---")
        for name, row in sorted(seeds.items()):
            print(
                f"  seed {name}: answered {row['answered']}/{len(items)}, "
                f"unsupported {row['unsupported_rate_test']:.3f} on "
                f"{row['answered_on_test']} test rows"
            )

    suffix = "" if seed == 0 else f"_seed{seed}"
    out_path = args.out or config.OUTPUT_DIR / f"primary_course_files_{retriever}{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "retriever": retriever,
                "backend": backend,
                "seed": seed,
                "corpus": "course_files",
                "metric": "unsupported-answer rate among answered questions",
                "support_rule": "partial counts as unsupported",
                "judge": {
                    "model": config.GENERATOR_MODEL,
                    "labels": list(LABELS),
                    "source": "src/support_judge.py",
                },
                "split": {
                    "source": "outputs/phase2/benchmark.json" if args.published else "declared question split (released benchmark fallback)",
                    "validation": int(len(validation)),
                    "test": int(len(test)),
                    "answered_validation": len(pool_val),
                    "answered_test": len(pool_test),
                },
                "b2": {
                    "answered": len(answered),
                    "of": len(items),
                    "risk_test": b2_risk,
                    "label_counts": {label: label_counts.get(label, 0) for label in LABELS},
                    "no_citation": int(sum(items[i]["no_citation"] for i in answered)),
                    "refusal_like": {
                        "answered_rows": len(refusal_like),
                        "judged_unsupported": int(
                            sum(items[i]["answer_unsupported"] for i in refusal_like)
                        ),
                        "risk_test_excluding_them": (
                            float(
                                np.mean(
                                    [items[i]["answer_unsupported"] for i in strict_test]
                                )
                            )
                            if strict_test
                            else None
                        ),
                        "n_test_excluding_them": len(strict_test),
                    },
                    "by_class": {k: {"answered": v[0], "unsupported": v[1]} for k, v in by_class.items()},
                },
                "gates": rows,
                "curves": curves,
                "aurc_method": "expected prefix risk under uniform ordering within score ties",
                "seeds": seeds,
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
                "bonferroni_divisor": bonferroni,
            },
            handle,
            indent=2,
        )
    print(f"\nwrote {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
