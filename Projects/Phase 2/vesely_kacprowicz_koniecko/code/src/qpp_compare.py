"""G1 score-only gate against the published GeneralQPP numbers.

The proposal cites Vesely et al. 2026 (TSD) in Table 1: on ViDoRe over eight
domains, held-out 20 per cent per domain from stratified 80/20 splits at seed
42, weighted mean with a Hit@10 target, GeneralQPP reaches AUROC 0.856,
Classic Full 0.835 and a local multimodal judge 0.649, predicting whether
fully relevant evidence is among the top retrieved pages.

G1 in the proposal is deliberately weaker than that: training-free statistics
of the retrieval scores (top score, relative gap, number of top-k scores
above half the top score) combined by an equal-weight rank average. This
module measures how far that gets on the one subset we hold, so the gap to
the published trained predictor is known before week 5 rather than after.

Not a like-for-like comparison, and the report must say so: one domain of
eight, English queries only, and no fitting at all on our side.

The same measurement runs on the course corpus (`python -m src.qpp_compare
course_files`), with the labels read from the annotated question set instead
of the qrels: the target is "an answerable question with one of its annotated
evidence pages in the top-k", the eligible pool is the answerable questions,
and the weak target is "any annotated page retrieved, whatever the class".
That mirrors the ViDoRe trio (grade-2 page in top-k, queries that have one,
any graded page) one for one; src/protocol.load_items spells out why a
partial or unanswerable question never counts as supported.

Run: python -m src.qpp_compare [corpus]
"""

import numpy as np

import config
from src.cached_run import CachedRun, cache_path
from src.corpus import load_vidore_qrels, load_vidore_queries

PUBLISHED = {
    "GeneralQPP (trained, 8 domains)": 0.856,
    "Classic Full (8 domains)": 0.835,
    "local multimodal judge (8 domains)": 0.649,
}

# How each corpus's three targets are described in the report; the row keys
# `target_in_topk`, `eligible` and `any_in_topk` are the same for both.
TARGET_TEXT = {
    "vidore_v3": (
        "fully relevant page in top-{k} (published target)",
        "same, restricted to queries that have one at all",
        "any graded page in top-{k}",
    ),
    "course_files": (
        "answerable question with an annotated evidence page in top-{k}",
        "same, restricted to the answerable questions",
        "any annotated page in top-{k}, whatever the class",
    ),
}


def average_ranks(values):
    """Ranks with ties averaged, as a rank-based AUROC needs."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    index = 0
    while index < len(values):
        stop = index
        while stop + 1 < len(values) and sorted_values[stop + 1] == sorted_values[index]:
            stop += 1
        ranks[order[index : stop + 1]] = (index + stop) / 2.0 + 1.0
        index = stop + 1
    return ranks


def auroc(scores, labels):
    """Mann-Whitney AUROC; None when one class is absent."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = average_ranks(scores)
    return (ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def features_at_k(scores, k):
    """The three G1 statistics of the proposal over the top-k scores."""
    top = scores[:k]
    s1 = float(top[0])
    s2 = float(top[1]) if len(top) > 1 else 0.0
    return {
        "top_score": s1,
        "relative_gap": (s1 - s2) / s1 if s1 > 0 else 0.0,
        "n_above_half_top": int((top > s1 / 2).sum()) if s1 > 0 else 0,
    }


def vidore_labels(gold, units):
    """The published target and its two companions, from graded qrels."""
    return {
        # the published target: is fully relevant evidence present?
        "target_in_topk": any(gold.get(u, 0) >= 2 for u in units),
        "any_in_topk": any(u in gold for u in units),
        "eligible": 2 in set(gold.values()),
    }


def course_labels(question, units):
    """The same trio read off one annotated question (src/questions.py)."""
    span_in_topk = any(u in question["evidence_units"] for u in units)
    answerable = question["klass"] == "answerable"
    return {
        "target_in_topk": answerable and span_in_topk,
        "any_in_topk": span_in_topk,
        "eligible": answerable,
    }


def course_gold(ids, name):
    """The annotated questions, checked row for row against `ids`."""
    from src.questions import check_alignment, load_gold_items

    gold = load_gold_items()
    check_alignment(name, ids, gold)
    return gold


def evaluate(retriever, k=10, subset=None, corpus=None):
    corpus = corpus or config.CORPUS
    if corpus == "course_files":
        run = CachedRun(retriever, corpus=corpus)
        gold = course_gold(run.query_ids, retriever + " cache")
        rows = []
        for row, question in enumerate(gold):
            pages = run.top_pages[row][:k]
            scores = run.page_scores[row][:k]
            units = [run.corpus_ids[int(p)] for p in pages]
            rows.append({"features": features_at_k(scores, k), **course_labels(question, units)})
        return rows

    run = CachedRun(retriever, subset)
    subset = run.subset
    qrels = load_vidore_qrels(subset)
    english = {q["query_id"] for q in load_vidore_queries(subset)}

    rows = []
    for query_id, row in zip(run.query_ids, range(len(run.query_ids))):
        if query_id not in english or query_id not in qrels:
            continue
        pages = run.top_pages[row][:k]
        scores = run.page_scores[row][:k]
        units = [f"{subset}/{run.corpus_ids[int(p)]}" for p in pages]
        rows.append({"features": features_at_k(scores, k), **vidore_labels(qrels[query_id], units)})
    return rows


def evaluate_bm25(k=10, subset=None, corpus=None):
    """The same measurement for the BM25 passage run, from its committed file.

    BM25 is the only retriever in scope for this phase, so the G1 gate has to
    be measured on it rather than on the two cached page runs. The retrieval
    unit differs -- a passage, not a page -- but the qrels are graded per page
    and `unit_id` names the page a passage came from, so the target is the
    same question: is fully relevant evidence among the retrieved units?

    Needs `retrieval_..._bm25_top{k}.jsonl`:
        python main.py --retriever bm25 --top-k 10 --arms ""
    (an empty `--arms` keeps the committed top-5 answer files untouched).
    """
    import json

    corpus = corpus or config.CORPUS
    if corpus == "course_files":
        stem = "course_files"
    else:
        subset = subset or config.VIDORE_SUBSET
        stem = corpus.replace("_v3", "") + "_" + subset
    path = config.OUTPUT_DIR / f"retrieval_{stem}_bm25_top{k}.jsonl"
    if not path.exists():
        raise SystemExit(
            f"missing {path.name}; run: python main.py --corpus {corpus} --retriever bm25 "
            f'--top-k {k} --arms ""'
        )
    with open(path, encoding="utf-8") as handle:
        run = [json.loads(line) for line in handle if line.strip()]

    def features(row):
        hits = row["hits"][:k]
        units = [hit["unit_id"] for hit in hits]
        scores = np.array([hit["score"] for hit in hits], dtype=float)
        return features_at_k(scores, k), units

    rows = []
    if corpus == "course_files":
        gold = course_gold([row["query_id"] for row in run], path.name)
        for row, question in zip(run, gold):
            stats, units = features(row)
            rows.append({"features": stats, **course_labels(question, units)})
        return rows

    qrels = load_vidore_qrels(subset)
    for row in run:
        if row["query_id"] not in qrels:
            continue
        stats, units = features(row)
        rows.append({"features": stats, **vidore_labels(qrels[row["query_id"]], units)})
    return rows


def report(retriever, k=10, subset=None, corpus=None):
    corpus = corpus or config.CORPUS
    rows = (
        evaluate_bm25(k=k, subset=subset, corpus=corpus)
        if retriever == "bm25"
        else evaluate(retriever, k=k, subset=subset, corpus=corpus)
    )
    names = ["top_score", "relative_gap", "n_above_half_top"]
    what = "annotated questions" if corpus == "course_files" else "English queries"
    print(f"\n=== {retriever}, top-{k}, {len(rows)} {what} ===")

    text_target, text_eligible, text_any = (t.format(k=k) for t in TARGET_TEXT[corpus])
    for target, label, pool in [
        ("target_in_topk", text_target, rows),
        ("target_in_topk", text_eligible, [r for r in rows if r["eligible"]]),
        ("any_in_topk", text_any, rows),
    ]:
        labels = [r[target] for r in pool]
        positives = sum(labels)
        print(f"\n  target: {label}")
        print(f"    positives {positives}/{len(pool)}")
        if positives in (0, len(pool)):
            print("    AUROC undefined (one class absent)")
            continue
        columns = {n: [r["features"][n] for r in pool] for n in names}
        for name in names:
            value = auroc(columns[name], labels)
            print(f"    {name:20s} AUROC {value:.3f}" if value else f"    {name:20s} n/a")
        # the proposal's G1: equal-weight average of the feature ranks
        combined = sum(average_ranks(columns[n]) for n in names) / len(names)
        value = auroc(combined, labels)
        print(f"    {'G1 rank average':20s} AUROC {value:.3f}")


def general_qpp_report(retriever, k=10, subset=None, corpus=None):
    """GeneralQPP's own fitted model (src/general_qpp.py), a real baseline
    rather than the PUBLISHED citation below.

    Cosine-similarity scaled, so this only runs against the cached visual
    retrievers: BM25's unbounded scores would break the model's 0.5/0.7/0.8
    thresholded features. ColPali/Nemotron's raw scores are a token-summed
    MaxSim, not a single cosine similarity either, so each row is divided by
    its query's token count (`n_tokens`) first -- the same per-token-average
    magnitude the model was trained on. The model itself was fit on six
    other ViDoRe V3 domains with computer_science held out entirely
    (scripts/train_general_qpp.py); this function only loads and scores it.
    On the course corpus the transfer is one step further out: a different
    domain, a different retriever and a corpus the model never saw.
    """
    if not config.GENERAL_QPP_MODEL_PATH.exists():
        print(
            f"\n  GeneralQPP: no fitted model at {config.GENERAL_QPP_MODEL_PATH}, "
            "run scripts/train_general_qpp.py first"
        )
        return

    from src.general_qpp import GeneralQPPExtractor, load_fitted_model
    from src.general_qpp import predict as gqpp_predict

    corpus = corpus or config.CORPUS
    course = corpus == "course_files"
    subset = subset or config.VIDORE_SUBSET
    with np.load(cache_path(retriever, subset, corpus), allow_pickle=True) as data:
        similarity = data["similarity"]
        n_tokens = data["n_tokens"].astype(np.float32)
        query_ids = [str(q) for q in data["query_ids"]]
        corpus_ids = [str(c) for c in data["corpus_ids"]]
    normalized = similarity / n_tokens[:, None]

    extractor = GeneralQPPExtractor(tau=config.GENERAL_QPP_TAU)
    scaler, model = load_fitted_model()

    if course:
        # positional, like every other course-corpus join (duplicate ids)
        queries = [
            (row, question["text"], question)
            for row, question in enumerate(course_gold(query_ids, retriever + " cache"))
        ]
    else:
        qrels = load_vidore_qrels(subset)
        row_of = {query_id: i for i, query_id in enumerate(query_ids)}
        queries = [
            (row_of[q["query_id"]], q["text"], qrels[q["query_id"]])
            for q in load_vidore_queries(subset)
            if q["query_id"] in row_of and q["query_id"] in qrels
        ]

    features, labels_target, labels_any, eligible = [], [], [], []
    for row, text, gold in queries:
        order = np.argsort(similarity[row])[::-1][:k]
        units = [corpus_ids[i] if course else f"{subset}/{corpus_ids[i]}" for i in order]
        labels = course_labels(gold, units) if course else vidore_labels(gold, units)
        features.append(extractor.extract(text, normalized[row]).to_vector())
        labels_target.append(labels["target_in_topk"])
        labels_any.append(labels["any_in_topk"])
        eligible.append(labels["eligible"])

    scores = gqpp_predict(scaler, model, np.array(features))
    labels_target = np.array(labels_target)
    labels_any = np.array(labels_any)
    eligible = np.array(eligible)

    held_out = (
        "fitted on six ViDoRe domains, never saw this corpus"
        if course
        else "fitted, computer_science held out of training"
    )
    print(f"\n  GeneralQPP ({held_out}), top-{k}:")
    text_target, text_eligible, text_any = (t.format(k=k) for t in TARGET_TEXT[corpus])
    for label, target, mask in [
        (text_target, labels_target, None),
        (text_eligible, labels_target, eligible),
        (text_any, labels_any, None),
    ]:
        y = target[mask] if mask is not None else target
        s = scores[mask] if mask is not None else scores
        positives = int(y.sum())
        print(f"\n    target: {label}")
        print(f"      positives {positives}/{len(y)}")
        if positives in (0, len(y)):
            print("      AUROC undefined (one class absent)")
            continue
        value = auroc(s, y)
        print(f"      {'GeneralQPP':20s} AUROC {value:.3f}")


if __name__ == "__main__":
    import sys

    corpus = sys.argv[1] if len(sys.argv) > 1 else config.CORPUS
    if corpus not in config.CORPORA:
        raise SystemExit(f"unknown corpus {corpus!r}, expected one of {config.CORPORA}")
    # BM25 is this phase's only retriever, so it is reported first; the two
    # cached page runs stay below as the secondary, off-plan configuration.
    # GeneralQPP is skipped for BM25: its features assume cosine-similarity
    # scaled scores, which BM25's unbounded term-frequency scores are not.
    report("bm25", k=10, corpus=corpus)
    for retriever in ("colpali", "nemotron"):
        report(retriever, k=10, corpus=corpus)
        general_qpp_report(retriever, k=10, corpus=corpus)
    print("\npublished on ViDoRe, eight domains, Hit@10 target:")
    for name, value in PUBLISHED.items():
        print(f"  {name:36s} {value:.3f}")
    if corpus == "course_files":
        print(
            "\nA different corpus, retriever and label definition from the published\n"
            "setting, so the numbers above are not comparable with these; they say\n"
            "how far a training-free gate gets on the annotated course set."
        )
    else:
        print(
            "\nOne domain of eight, English only, nothing fitted on our side, so these\n"
            "are indicative of the training-free ceiling, not a replication."
        )
