"""Run the unified protocol over B1, B2 and G1, and size the calibration split.

Two questions, one run:

1. What do the three arms look like under *one* protocol -- the same shared
   top-5 run, the same split, thresholds calibrated the way proposal section 4
   specifies (coverage matched to B2 on the validation split), the same
   metrics with Bonferroni-corrected bootstrap intervals?
2. How much data does that calibration actually need? The proposal budgets 40
   validation items. This script holds the 80-item test split fixed and
   redraws the calibration set at several sizes to show what 40 buys.

Everything runs on CPU from committed artifacts. No API calls, no GPU.

Run: python scripts/run_protocol.py [retriever] [backend] [corpus]
     python scripts/run_protocol.py bm25 local                # ViDoRe fallback
     python scripts/run_protocol.py bm25 local course_files   # the annotated set

On the course corpus the labels come from the annotated question set instead
of the ViDoRe qrels (src/protocol.load_items explains both), and the result is
written to protocol_course_files_<retriever>.json so the two are never pooled.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.protocol import (  # noqa: E402
    BOOTSTRAP_SAMPLES,
    CALIBRATION_FRACTION,
    CALIBRATION_REPEATS,
    G1_FEATURES,
    RISK_LABELS,
    SPLIT_SEED,
    b1_scores,
    bootstrap_difference,
    declared_split,
    g1_scores,
    load_items,
    masked_errors,
    risk_at,
    risk_coverage,
    split_sizes,
    stratified_split,
    tau_for_coverage,
)
from src.qpp_compare import auroc  # noqa: E402

RISK_LABEL = RISK_LABELS["vidore_v3"]  # default; main() picks the corpus's own
# Sizes below the calibration third, so each one admits many distinct draws;
# a size equal to the pool would print a spurious zero spread. The operating
# point itself (the full third) is measured separately, by redrawing the whole
# split, which keeps its variability honest.
CALIBRATION_SIZES = (10, 20, 30, 40, 50, 60)


def unsupported_vector(items, indices, label=RISK_LABEL):
    """1.0 where an answer would not be backed by fully relevant evidence."""
    return np.array([not items[i][label] for i in indices], dtype=float)


def bconf_vector(items, indices):
    """B2+conf scores, with a missing confidence read as "refuse".

    A row has no confidence for one of two reasons: B2 abstained, so there is
    no answer to rate and the arm inherits that refusal, or the reply carried
    no parseable number. Both are scored 0, the refusing end of the scale --
    the first because it is what the arm does, the second because a scorer
    that failed to produce a score must not be credited with answering.
    """
    return np.array([items[i].get("bconf_score") or 0.0 for i in indices], dtype=float)


def arm_table(items, validation, test, rng, label=RISK_LABEL):
    """The three arms under one protocol. Returns printable rows + raw errors."""
    unsupported_val = unsupported_vector(items, validation, label)
    unsupported_test = unsupported_vector(items, test, label)

    # --- B2 sets the coverage every gate must match (proposal section 4) ---
    b2_val_coverage = float(
        np.mean([not items[i]["b2_abstained"] for i in validation])
    )
    b2_answered_test = np.array([not items[i]["b2_abstained"] for i in test])
    b2_test_coverage = float(b2_answered_test.mean())
    b2_risk = float(unsupported_test[b2_answered_test].mean())
    b2_errors = np.where(unsupported_test > 0, 1.0, 0.0)
    b2_errors[~b2_answered_test] = np.nan

    rows = [
        {
            "arm": "B2 plain RAG",
            "tau": None,
            "coverage": b2_test_coverage,
            "risk": b2_risk,
            "risk_matched": b2_risk,
            "aurc": None,
            "auroc": None,
        }
    ]
    errors = {"B2 plain RAG": b2_errors}
    matched = {"B2 plain RAG": b2_errors}

    scorers = {
        "B1 top score": (
            b1_scores(items, validation),
            b1_scores(items, test),
        ),
        "G1 rank average": (
            g1_scores(items, validation, validation),
            g1_scores(items, validation, test),
        ),
    }
    # the best single G1 component on slide 14, kept as a descriptive variant
    gap_val = np.array([items[i]["stats"]["relative_gap"] for i in validation])
    gap_test = np.array([items[i]["stats"]["relative_gap"] for i in test])
    scorers["G1 relative gap only"] = (gap_val, gap_test)

    # G2/G3 are optional: only added once every item carries a score, so a
    # run without them (main.py never called with --arms g2/g3) is unaffected.
    if all(item.get("g2_score") is not None for item in items):
        scorers["G2 reader margin"] = (
            np.array([items[i]["g2_score"] for i in validation]),
            np.array([items[i]["g2_score"] for i in test]),
        )
    if all(item.get("g3_score") is not None for item in items):
        scorers["G3 self-judge"] = (
            np.array([items[i]["g3_score"] for i in validation]),
            np.array([items[i]["g3_score"] for i in test]),
        )
    # G0 is the proposal's control, not a gate: a scorer that does not beat it
    # is reading the question rather than the evidence. B2+conf is the cheap
    # baseline any abstention claim has to beat.
    if all(item.get("g0_score") is not None for item in items):
        scorers["G0 query only"] = (
            np.array([items[i]["g0_score"] for i in validation]),
            np.array([items[i]["g0_score"] for i in test]),
        )
    if any(item.get("bconf_score") is not None for item in items):
        scorers["B2+conf verbalised"] = (
            bconf_vector(items, validation),
            bconf_vector(items, test),
        )

    for name, (val_scores, test_scores) in scorers.items():
        tau, _ = tau_for_coverage(val_scores, b2_val_coverage)
        risk, coverage = risk_at(test_scores, unsupported_test, tau)
        # risk the same scorer reaches if its threshold is moved on the test
        # split itself to B2's test coverage: the oracle-matched number, which
        # separates scorer quality from calibration transfer
        tau_oracle, _ = tau_for_coverage(test_scores, b2_test_coverage)
        risk_matched, _ = risk_at(test_scores, unsupported_test, tau_oracle)
        _, _, aurc = risk_coverage(test_scores, unsupported_test)
        rows.append(
            {
                "arm": name,
                "tau": tau,
                "coverage": coverage,
                "risk": risk,
                "risk_matched": risk_matched,
                "aurc": aurc,
                "auroc": auroc(test_scores, unsupported_test < 1),
            }
        )
        errors[name] = masked_errors(test_scores, unsupported_test, tau)
        # The proposal compares "at matched coverage". The calibrated tau does
        # not land on B2's test coverage (that miss is the calibration result,
        # below), so a bootstrap on it would compare risk at two different
        # coverages and read a coverage gap as a risk difference. The matched
        # vector moves the threshold on the test split to B2's coverage, which
        # is mildly optimistic for the gate and is the honest way to ask
        # whether the *scorer* is better than B2's own refusals.
        matched[name] = masked_errors(test_scores, unsupported_test, tau_oracle)

    # paired bootstrap of each gate against B2, Bonferroni over three arms
    deltas, deltas_matched = {}, {}
    for name in errors:
        if name == "B2 plain RAG":
            continue
        deltas[name] = bootstrap_difference(errors[name], b2_errors, rng)
        deltas_matched[name] = bootstrap_difference(matched[name], b2_errors, rng)
    return rows, deltas, deltas_matched, unsupported_val


def calibration_curve(items, pool, test, rng, label=RISK_LABEL):
    """How much the calibrated tau and its test risk move with split size."""
    unsupported_test = unsupported_vector(items, test, label)
    b2_pool_coverage_all = [not items[i]["b2_abstained"] for i in pool]
    out = []
    for size in CALIBRATION_SIZES:
        if size > len(pool):
            continue
        taus, coverages, risks, misses = [], [], [], []
        for _ in range(CALIBRATION_REPEATS):
            drawn, _ = stratified_split(items, list(pool), size, rng)
            if len(drawn) < 2:
                continue
            target = float(np.mean([not items[i]["b2_abstained"] for i in drawn]))
            cal_scores = g1_scores(items, drawn, drawn)
            test_scores = g1_scores(items, drawn, test)
            tau, _ = tau_for_coverage(cal_scores, target)
            risk, coverage = risk_at(test_scores, unsupported_test, tau)
            taus.append(tau)
            coverages.append(coverage)
            risks.append(risk)
            misses.append(abs(coverage - target))
        out.append(
            {
                "n_calibration": size,
                "tau_median": float(np.median(taus)),
                "tau_p5": float(np.quantile(taus, 0.05)),
                "tau_p95": float(np.quantile(taus, 0.95)),
                "coverage_median": float(np.median(coverages)),
                "coverage_p5": float(np.quantile(coverages, 0.05)),
                "coverage_p95": float(np.quantile(coverages, 0.95)),
                "risk_median": float(np.nanmedian(risks)),
                "risk_p5": float(np.nanquantile(risks, 0.05)),
                "risk_p95": float(np.nanquantile(risks, 0.95)),
                "miss_median_pp": float(100 * np.median(misses)),
                "miss_p90_pp": float(100 * np.quantile(misses, 0.90)),
                "coverage_spread_pp": float(
                    100 * (np.quantile(coverages, 0.95) - np.quantile(coverages, 0.05))
                ),
            }
        )
    return out, float(np.mean(b2_pool_coverage_all))


def operating_point(items, rng, label=RISK_LABEL):
    """Spread of tau and coverage when the whole split is redrawn each time."""
    n_calibration, _ = split_sizes(len(items))
    taus, coverages, misses = [], [], []
    for _ in range(CALIBRATION_REPEATS):
        drawn, rest = stratified_split(items, list(range(len(items))), n_calibration, rng)
        unsupported = unsupported_vector(items, rest, label)
        target = float(np.mean([not items[i]["b2_abstained"] for i in drawn]))
        tau, _ = tau_for_coverage(g1_scores(items, drawn, drawn), target)
        _, coverage = risk_at(g1_scores(items, drawn, rest), unsupported, tau)
        taus.append(tau)
        coverages.append(coverage)
        misses.append(abs(coverage - target))
    return {
        "n_calibration": int(n_calibration),
        "tau_p5": float(np.quantile(taus, 0.05)),
        "tau_p95": float(np.quantile(taus, 0.95)),
        "coverage_p5": float(np.quantile(coverages, 0.05)),
        "coverage_p95": float(np.quantile(coverages, 0.95)),
        "coverage_spread_pp": float(
            100 * (np.quantile(coverages, 0.95) - np.quantile(coverages, 0.05))
        ),
        "miss_median_pp": float(100 * np.median(misses)),
        "miss_p90_pp": float(100 * np.quantile(misses, 0.90)),
    }


def main():
    retriever = sys.argv[1] if len(sys.argv) > 1 else "bm25"
    backend = sys.argv[2] if len(sys.argv) > 2 else "api"
    corpus = sys.argv[3] if len(sys.argv) > 3 else config.CORPUS
    if corpus not in config.CORPORA:
        raise SystemExit(f"unknown corpus {repr(corpus)}, expected one of {config.CORPORA}")
    course = corpus == "course_files"
    risk_label = RISK_LABELS[corpus]
    corpus_name = corpus if course else corpus + "/" + config.VIDORE_SUBSET
    rng = np.random.default_rng(SPLIT_SEED)
    items = load_items(retriever, backend=backend, corpus=corpus)

    print("=" * 72)
    print("unified protocol: B1, B2, G1 on one shared run")
    print("=" * 72)
    print(
        f"corpus {corpus_name}, retriever {retriever}, B2 backend {backend}"
        + f", top-{config.TOP_K}, {len(items)}"
        + (" annotated questions" if course else " English queries")
    )
    classes = str(dict(Counter(i["klass"] for i in items)))
    if course:
        print(f"adjudicated answerability classes: {classes}")
        print(
            "risk proxy: answered on a partial or unanswerable question, or on an "
            f"answerable one without any of its annotated evidence pages in the top-{config.TOP_K}"
            + " (not entailment; the judge over answer points is still to come)"
        )
    else:
        print(f"proxy answerability classes: {classes}")
        print(
            f"risk proxy: answered without a fully relevant unit in the top-{config.TOP_K}"
            + " (not entailment; the 120 annotated items are not in yet)"
        )

    # The course set names its own 40/80 split; the fallback corpus has none,
    # so there a class-stratified third is drawn once at seed 42.
    validation, test = declared_split(items)
    split_source = "declared in questions.json"
    if validation is None:
        n_calibration, _ = split_sizes(len(items))
        validation, test = stratified_split(
            items, list(range(len(items))), n_calibration, rng
        )
        split_source = f"drawn at seed {SPLIT_SEED}"
    spare = np.array([], dtype=int)
    print(
        f"\nsplit {split_source}: calibration {len(validation)}, test {len(test)}"
        + " (one third / two thirds, class-stratified; the proposal's 40/80 is"
        + " the same ratio on 120 items)"
    )

    rows, deltas, deltas_matched, _ = arm_table(items, validation, test, rng, risk_label)

    print(f"\n--- arms on the {len(test)}-item test split ---")
    header = (
        "arm".ljust(22)
        + "cover".rjust(7)
        + "risk".rjust(7)
        + "risk@B2cov".rjust(12)
        + "AURC".rjust(7)
        + "AUROC".rjust(7)
    )
    print(header)
    for row in rows:
        print(
            f'{row["arm"]:<22}'
            + f'{row["coverage"]:7.3f}'
            + f'{row["risk"]:7.3f}'
            + f'{row["risk_matched"]:12.3f}'
            + (f'{row["aurc"]:.3f}' if row["aurc"] else "--").rjust(7)
            + (f'{row["auroc"]:.3f}' if row["auroc"] else "--").rjust(7)
        )

    print(
        f"\n--- gate minus B2, proxy risk, {BOOTSTRAP_SAMPLES}"
        + "-sample paired bootstrap, Bonferroni over 3 arms (98.3% interval) ---"
    )
    for label, table in (
        ("at matched coverage (the proposal's comparison)", deltas_matched),
        ("at the calibrated threshold (coverage differs, read with care)", deltas),
    ):
        print("  " + label)
        for name, (mean, low, high) in table.items():
            verdict = "undetectable" if low < 0 < high else "detectable"
            print(f"    {name:22}{mean:+8.3f}  [{low:+.3f}, {high:+.3f}]  {verdict}")

    # the degenerate feature, at the k the pipeline actually uses
    counts = Counter(i["stats"]["n_above_half_top"] for i in items)
    print(
        f"\nn_above_half_top at k={config.TOP_K}: {dict(sorted(counts.items()))} -> "
        + f"{(100 * counts.most_common(1)[0][1] / len(items)):.1f}%"
        + " of queries share one value, so the feature carries almost no signal"
    )

    print("\n" + "=" * 72)
    print("how much calibration data does the gate need?")
    print("=" * 72)
    pool = np.array(sorted(set(validation.tolist()) | set(spare.tolist())))
    curve, pool_coverage = calibration_curve(items, pool, test, rng, risk_label)
    print(
        f"test split fixed at {len(test)} items; calibration sets redrawn {CALIBRATION_REPEATS}"
        + f" times from the remaining {len(pool)};"
        + f" G1 scorer; target coverage = B2's on each draw (~{pool_coverage:.3f} overall)"
    )
    print(
        "\n"
        + "n_cal".ljust(7)
        + "tau 5-95%".rjust(20)
        + "test coverage 5-95%".rjust(24)
        + "test risk 5-95%".rjust(22)
    )
    for row in curve:
        print(
            f'{row["n_calibration"]:<7}'
            + f'{row["tau_p5"]:.3f}-{row["tau_p95"]:.3f}'.rjust(20)
            + (
                f'{row["coverage_p5"]:.3f}-{row["coverage_p95"]:.3f} '
                f'({row["coverage_spread_pp"]:.0f} pp)'
              ).rjust(24)
            + f'{row["risk_p5"]:.3f}-{row["risk_p95"]:.3f}'.rjust(22)
            + f'{row["miss_median_pp"]:.0f} pp (p90 {row["miss_p90_pp"]:.0f})'.rjust(16)
        )

    # The operating point itself: a size equal to the pool admits one draw, so
    # the whole split is redrawn instead -- calibration third and test two
    # thirds both fresh each time. That folds in the test split's own noise,
    # which is the number a reader of the report actually lives with.
    operating = operating_point(items, rng, risk_label)
    print(
        f"\nat the operating point (calibration third = {operating['n_calibration']}"
        + f" items, whole split redrawn {CALIBRATION_REPEATS} times):"
    )
    print(
        f'  tau {operating["tau_p5"]:.3f}-{operating["tau_p95"]:.3f}, '
        + f'test coverage {operating["coverage_p5"]:.3f}-{operating["coverage_p95"]:.3f} '
        + f'({operating["coverage_spread_pp"]:.0f} pp), '
        + f'coverage miss {operating["miss_median_pp"]:.0f} pp (p90 {operating["miss_p90_pp"]:.0f})'
    )

    # the two corpora are never pooled, so the course result gets its own name
    out_name = ("protocol_course_files_" if course else "protocol_") + retriever + ".json"
    out_path = config.OUTPUT_DIR / out_name
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "retriever": retriever,
                "corpus": corpus_name,
                "risk_label": risk_label,
                "split": {
                    "source": split_source,
                    "validation_ids": [items[i]["query_id"] for i in validation],
                    "seed": SPLIT_SEED,
                    "calibration_fraction": CALIBRATION_FRACTION,
                    "calibration": int(len(validation)),
                    "test": int(len(test)),
                    "unused": int(len(spare)),
                },
                "arms": rows,
                "gate_minus_b2_matched": {
                    k: list(v) for k, v in deltas_matched.items()
                },
                "gate_minus_b2_calibrated": {k: list(v) for k, v in deltas.items()},
                "calibration_curve": curve,
                "operating_point": operating,
                "g1_features": list(G1_FEATURES),
                "n_above_half_top_counts": {str(k): v for k, v in sorted(counts.items())},
            },
            handle,
            indent=2,
        )
    print(f"\nwrote {out_path.name}")


if __name__ == "__main__":
    main()
