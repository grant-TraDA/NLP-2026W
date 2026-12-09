"""The unified decision protocol of the proposal, run over B1, B2 and G1.

Proposal section 4 fixes one protocol for every arm:

* all arms consume the *identical* shared top-k run (Table 2 caption);
* "for each scorer, the threshold tau is set on the validation split so that
  coverage equals that of B2, then swept for the full risk-coverage curve";
* the gated arms are compared with the RAG baseline **at matched coverage**,
  Bonferroni-corrected over three arms;
* 1,000-sample bootstrap intervals over questions;
* the question set is 120 items, 40 validation and 80 test.

This module implements that protocol end to end on the public fallback corpus,
because `data/questions/questions.json` is still `{}`. Two consequences, and
the report must carry both:

1. **The risk label is a retrieval proxy, not entailment.** ViDoRe has graded
   relevance, not answer-support annotation, so "unsupported" here means *no
   fully relevant (grade 2) unit among the retrieved top-k*. The proposal's
   primary metric is the share of answered questions not entailed by the cited
   passages, which needs the 120 annotated items and the LLM judge. Every
   number below is therefore a protocol rehearsal, not a result for D2.
2. **The gates are applied post hoc, which is exact for G1.** G1 reads only
   retrieval-score statistics, which are identical across arms by the shared
   run, and the gate does not alter the prompt: gating the committed B2 rows
   gives the same answers as re-running B2 behind the gate, at no API cost.
   G2 and G3 do call their own models (src/reader.py, src/judge.py), but they
   call them once, up front, into their own `scores_G2_*`/`scores_G3_*`
   files (`main.py --arms g2` / `g3`); this module only reads those back, the
   same as it does for B1/B2.

The 40-item calibration split of the proposal is small for a threshold set by
coverage matching, so `calibration_curve()` measures the cost directly: it
holds the 80-item test split fixed and redraws the calibration set at several
sizes, reporting how far tau, the realised coverage and the test risk move.

Run: python -m src.protocol
"""

import json

import numpy as np

import config
from src.corpus import load_vidore_qrels, load_vidore_queries
from src.qpp_compare import average_ranks

# GeneralQPP splits its ViDoRe data at seed 42 (proposal, Table 1); the same
# seed is used here so the two protocols are at least seeded alike.
SPLIT_SEED = 42
BOOTSTRAP_SAMPLES = 1000
CALIBRATION_REPEATS = 400
ARMS_COMPARED = 3  # Bonferroni divisor fixed by the proposal, not by this run

G1_FEATURES = ("top_score", "relative_gap", "n_above_half_top")

# The proposal splits its 120-item set 40/80, which is exactly one third for
# calibration and two thirds for test. The fallback corpus is larger (215
# English queries), so the *ratio* is what carries over, not the absolute 40:
# a third calibrates the threshold, two thirds measure it. Keeping the ratio
# rather than the number is a scaling of the proposal's protocol, not a
# departure from it -- worth one sentence in the report, no rebuttal needed.
CALIBRATION_FRACTION = 1.0 / 3.0


def split_sizes(n_items, fraction=CALIBRATION_FRACTION):
    """(calibration, test) sizes for a set of this size."""
    calibration = int(round(fraction * n_items))
    return calibration, n_items - calibration


# ---------------------------------------------------------------------
# data
# ---------------------------------------------------------------------
# The proxy risk label each corpus supports (see load_items). Both are
# retrieval proxies: neither is the entailment judgment of the proposal.
RISK_LABELS = {"vidore_v3": "grade2_in_topk", "course_files": "evidence_in_topk"}


def load_items(retriever="bm25", subset=None, backend="api", corpus=None, seed=0):
    """Join the shared retrieval run, the B1/B2 rows and any G2/G3 scores.

    G2 and G3 are optional: their score files are only read if present, so
    a run with just B1/B2/G1 keeps working unchanged (see src/judge.py,
    src/reader.py for how those files are produced).

    `corpus` picks where the labels come from. On the ViDoRe fallback the
    risk label `grade2_in_topk` and the answerability class are both proxies
    read off the graded qrels. On the course corpus both come from the
    annotated question set: the class is the adjudicated answerability, and
    the risk label `evidence_in_topk` is true when an *answerable* question
    has at least one of its annotated evidence pages among the retrieved
    top-k units. A partial or unanswerable question is never "supported",
    exactly as a ViDoRe query without a grade-2 page anywhere is never
    supported under `grade2_in_topk`. `span_in_topk` keeps the weaker reading
    (an annotated page was retrieved, whatever the class) for description.
    """
    corpus = corpus or config.CORPUS
    if corpus == "course_files":
        stem = "course_files"
    else:
        subset = subset or config.VIDORE_SUBSET
        stem = corpus.replace("_v3", "") + "_" + subset
    run_path = config.OUTPUT_DIR / ("retrieval_" + stem + "_" + retriever + "_top5.jsonl")
    b1_path = config.OUTPUT_DIR / ("answers_B1_" + stem + "_" + retriever + ".jsonl")
    b2_path = config.OUTPUT_DIR / (
        "answers_B2_" + stem + "_" + retriever + "_" + backend + f"_seed{seed}.jsonl"
    )
    g2_path = config.OUTPUT_DIR / ("scores_G2_" + stem + "_" + retriever + ".jsonl")
    g3_path = config.OUTPUT_DIR / (
        "scores_G3_" + stem + "_" + retriever + "_" + backend + ".jsonl"
    )
    # G0 reads no passage, so one file serves every retriever; B2+conf rates
    # B2's own answers, so it is tied to the retriever and the seed.
    g0_path = config.OUTPUT_DIR / ("scores_G0_" + stem + ".jsonl")
    bconf_path = config.OUTPUT_DIR / (
        "scores_Bconf_" + stem + "_" + retriever + "_" + backend + f"_seed{seed}.jsonl"
    )
    for path in (run_path, b1_path, b2_path):
        if not path.exists():
            raise SystemExit("missing " + path.name + "; run main.py first")

    if corpus == "course_files":
        return _course_items(
            run_path, b1_path, b2_path, g2_path, g3_path, g0_path, bconf_path
        )

    def rows(path):
        return {row["query_id"]: row for row in _parsed(path)}

    run, b1, b2 = rows(run_path), rows(b1_path), rows(b2_path)
    g2 = rows(g2_path) if g2_path.exists() else {}
    g3 = rows(g3_path) if g3_path.exists() else {}
    g0 = rows(g0_path) if g0_path.exists() else {}
    bconf = rows(bconf_path) if bconf_path.exists() else {}
    qrels = load_vidore_qrels(subset)
    english = [q["query_id"] for q in load_vidore_queries(subset)]

    items = []
    for query_id in english:
        if query_id not in run or query_id not in qrels:
            continue
        units = [hit["unit_id"] for hit in run[query_id]["hits"]]
        gold = qrels[query_id]
        grades = set(gold.values())
        items.append(
            {
                "query_id": query_id,
                "stats": run[query_id]["score_stats"],
                # --- proxy risk labels (see the module docstring) ---
                "grade2_in_topk": any(gold.get(unit, 0) >= 2 for unit in units),
                "any_in_topk": any(unit in gold for unit in units),
                # --- proxy answerability class, mirroring 60/30/30 ---
                "klass": (
                    "answerable" if 2 in grades else "partial" if grades else "unanswerable"
                ),
                "b1_abstained": b1[query_id]["abstained"],
                "b2_abstained": b2[query_id]["abstained"],
                "g2_score": g2[query_id]["score"] if query_id in g2 else None,
                "g3_score": g3[query_id]["score"] if query_id in g3 else None,
                "g0_score": g0[query_id]["score"] if query_id in g0 else None,
                "bconf_score": (
                    bconf[query_id]["score"] if query_id in bconf else None
                ),
            }
        )
    return items


def _parsed(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _course_items(
    run_path, b1_path, b2_path, g2_path, g3_path, g0_path=None, bconf_path=None
):
    """load_items for the course corpus: labels from the annotated set.

    Joined by position, not by id, because the question set carries duplicate
    ids and every output file preserves question order; the alignment check
    turns any drift between the files and the question set into an error.
    """
    from src.questions import check_alignment, load_gold_items

    gold = load_gold_items()
    tables = {"retrieval run": _parsed(run_path), "B1": _parsed(b1_path), "B2": _parsed(b2_path)}
    if g2_path.exists():
        tables["G2"] = _parsed(g2_path)
    if g3_path.exists():
        tables["G3"] = _parsed(g3_path)
    if g0_path is not None and g0_path.exists():
        tables["G0"] = _parsed(g0_path)
    if bconf_path is not None and bconf_path.exists():
        tables["B2+conf"] = _parsed(bconf_path)
    for name, table in tables.items():
        check_alignment(name, [row["query_id"] for row in table], gold)
    run, b1, b2 = tables["retrieval run"], tables["B1"], tables["B2"]
    g2, g3 = tables.get("G2"), tables.get("G3")
    g0, bconf = tables.get("G0"), tables.get("B2+conf")

    items = []
    for index, question in enumerate(gold):
        units = [hit["unit_id"] for hit in run[index]["hits"]]
        span_in_topk = any(unit in question["evidence_units"] for unit in units)
        items.append(
            {
                "query_id": question["query_id"],
                "row": index,
                "stats": run[index]["score_stats"],
                # --- proxy risk labels (see load_items) ---
                "evidence_in_topk": question["klass"] == "answerable" and span_in_topk,
                "span_in_topk": span_in_topk,
                # --- the adjudicated class and the declared split, not proxies ---
                "klass": question["klass"],
                "split": question.get("split", ""),
                "b1_abstained": b1[index]["abstained"],
                "b2_abstained": b2[index]["abstained"],
                "g2_score": g2[index]["score"] if g2 is not None else None,
                "g3_score": g3[index]["score"] if g3 is not None else None,
                "g0_score": g0[index]["score"] if g0 is not None else None,
                "bconf_score": (
                    bconf[index]["score"] if bconf is not None else None
                ),
            }
        )
    return items


def declared_split(items):
    """(validation, test) index arrays from the items' own `split` field.

    The course set names its 40/80 split in questions.json
    (scripts/assign_splits.py draws it once, class-stratified, at SPLIT_SEED),
    so every run of every arm calibrates on the same 40 items and reports on
    the same 80. A split redrawn per run would make two numbers in the report
    incomparable, and the leakage check of the Phase 2 rubric needs a split
    that is written down. Returns (None, None) when the field is not filled in,
    so the ViDoRe fallback -- which has no annotated split -- keeps drawing its
    own class-stratified third.
    """
    if not items or any(item.get("split") not in config.SPLITS for item in items):
        return None, None
    validation = [i for i, item in enumerate(items) if item["split"] == "validation"]
    test = [i for i, item in enumerate(items) if item["split"] == "test"]
    if not validation or not test:
        return None, None
    return np.array(validation), np.array(test)


def stratified_split(items, indices, size, rng):
    """Draw `size` class-stratified items out of `indices`; returns (drawn, rest)."""
    by_class = {}
    for index in indices:
        by_class.setdefault(items[index]["klass"], []).append(index)
    drawn = []
    for klass in sorted(by_class):
        members = np.array(sorted(by_class[klass]))
        take = int(round(size * len(members) / len(indices)))
        drawn.extend(rng.permutation(members)[:take].tolist())
    drawn = sorted(drawn)
    rest = sorted(set(indices) - set(drawn))
    return np.array(drawn), np.array(rest)


# ---------------------------------------------------------------------
# arm scores
# ---------------------------------------------------------------------
def b1_scores(items, indices):
    """B1 gates on the raw top retrieval score (proposal, Table 2)."""
    return np.array([items[i]["stats"]["top_score"] for i in indices], dtype=float)


def g1_scores(items, calibration_indices, indices):
    """G1: equal-weight average of the three feature ranks.

    The proposal defines the rank average over a pooled set, which leaves the
    protocol under-specified: a deployable gate must score one query at a time.
    Here each feature is mapped through the empirical CDF **of the calibration
    split** and the three percentiles are averaged, which reduces to the
    pooled rank average when the two sets coincide. The report must state this
    choice; it is a specification gap in the proposal, not a free parameter.
    """
    percentiles = np.zeros(len(indices), dtype=float)
    for name in G1_FEATURES:
        reference = np.sort(
            np.array([items[i]["stats"][name] for i in calibration_indices], dtype=float)
        )
        values = np.array([items[i]["stats"][name] for i in indices], dtype=float)
        # mid-rank ECDF, so ties land between their neighbours
        below = np.searchsorted(reference, values, side="left")
        at_or_below = np.searchsorted(reference, values, side="right")
        percentiles += (below + at_or_below) / (2.0 * len(reference))
    return percentiles / len(G1_FEATURES)


def pooled_g1_ranks(items, indices):
    """G1 exactly as written in the proposal: ranks pooled over the set."""
    columns = [
        average_ranks([items[i]["stats"][name] for i in indices]) for name in G1_FEATURES
    ]
    return sum(columns) / len(columns)


# ---------------------------------------------------------------------
# calibration and risk
# ---------------------------------------------------------------------
def tau_for_coverage(scores, target_coverage):
    """Threshold at the requested descending-score rank.

    Ties are retained together and may exceed the target. The returned
    fraction is the nominal rank fraction; risk_at reports actual coverage.
    """
    ordered = np.sort(scores)[::-1]
    answered = max(1, int(np.floor(target_coverage * len(scores))))
    if answered >= len(scores):
        return float(ordered[-1]), 1.0
    return float(ordered[answered - 1]), answered / len(scores)


def risk_at(scores, unsupported, tau):
    """Proxy risk among answered items, and the coverage it was taken at."""
    answered = scores >= tau
    if not answered.any():
        return float("nan"), 0.0
    return float(unsupported[answered].mean()), float(answered.mean())


def risk_coverage(scores, unsupported):
    """Expected curve under uniform random ordering within score ties.

    Fractional coverage inside a tie is randomized; a deterministic threshold
    retains the whole tie group. AURC is the mean of these prefix risks.
    """
    scores = np.asarray(scores, dtype=float)
    errors = np.asarray(unsupported, dtype=float)
    if scores.ndim != 1 or scores.shape != errors.shape or not len(scores):
        raise ValueError("scores and errors must be nonempty aligned vectors")
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(errors)):
        raise ValueError("scores and errors must be finite")
    if np.any((errors < 0) | (errors > 1)):
        raise ValueError("errors must lie in [0, 1]")
    order = np.argsort(-scores)
    scores, errors = scores[order], errors[order]
    risks = np.empty(len(scores))
    previous_errors = 0.0
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[end] == scores[start]:
            end += 1
        size = end - start
        group_errors = errors[start:end].sum()
        steps = np.arange(1, size + 1)
        risks[start:end] = (previous_errors + steps * group_errors / size) / (start + steps)
        previous_errors += group_errors
        start = end
    coverages = np.arange(1, len(scores) + 1) / len(scores)
    return coverages, risks, float(np.mean(risks))


def bootstrap_difference(errors_a, errors_b, rng, samples=BOOTSTRAP_SAMPLES, divisor=ARMS_COMPARED):
    """Percentile interval for (risk_a - risk_b) over resampled questions.

    Both arms are resampled on the *same* question draw, which is what pairs
    the comparison. An item an arm abstained on carries NaN for that arm and
    contributes nothing to its mean, exactly as at matched coverage.
    """
    size = len(errors_a)
    deltas = np.empty(samples)
    for sample in range(samples):
        pick = rng.integers(0, size, size)
        a, b = errors_a[pick], errors_b[pick]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        deltas[sample] = (
            (a.mean() if len(a) else np.nan) - (b.mean() if len(b) else np.nan)
        )
    deltas = deltas[~np.isnan(deltas)]
    # Bonferroni over the family of comparisons the caller is making: three
    # arms in the proposal's protocol, one per gate in the primary-metric run.
    alpha = 0.05 / max(1, divisor)
    return (
        float(np.mean(deltas)),
        float(np.quantile(deltas, alpha / 2)),
        float(np.quantile(deltas, 1 - alpha / 2)),
    )


def masked_errors(scores, unsupported, tau):
    """Per-question error vector with NaN where the arm abstained."""
    out = np.where(unsupported, 1.0, 0.0)
    out[scores < tau] = np.nan
    return out
