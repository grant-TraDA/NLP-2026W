"""Score a completed run against frozen references, grouped by role and criterion."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from llm import LABELS
from rules import DETAILS, QUESTIONS


def classification_metrics(pairs):
    matrix = Counter(pairs)
    classes = {}
    for label in LABELS:
        support = sum(count for (actual, _), count in matrix.items() if actual == label)
        predicted = sum(count for (_, prediction), count in matrix.items() if prediction == label)
        correct = matrix[label, label]
        classes[label] = {
            "support": support,
            "precision": correct / predicted if predicted else None,
            "recall": correct / support if support else None,
            "f1": 2 * correct / (support + predicted) if support + predicted else None,
        }
    supported = [item["f1"] for item in classes.values() if item["support"]]
    decided = sum(count for (_, prediction), count in matrix.items()
                  if prediction not in {"UNCLEAR", "NO_PREDICTION"})
    correct = sum(matrix[label, label] for label in LABELS)
    return {
        "cases": len(pairs),
        "failed_or_missing_predictions": sum(count for (_, prediction), count in matrix.items()
                                             if prediction == "NO_PREDICTION"),
        "decision_coverage": decided / len(pairs),
        "accuracy_at_coverage": correct / decided if decided else None,
        "macro_f1": sum(supported) / len(supported),
        "classes": classes,
        "confusion": {actual: {prediction: count for (truth, prediction), count in matrix.items()
                              if truth == actual}
                      for actual in LABELS if any(truth == actual for truth, _ in matrix)},
    }


def add_evidence_count(counts, evidence, passage_ids, spans):
    candidates = [evidence[key] for key in passage_ids]
    found = sum(
        any(p["page"] == span["page"] and p["start"] <= span["start"] and p["end"] >= span["end"]
            for p in candidates)
        for span in spans
    )
    counts.update({"spans": len(spans), "retrieved_spans": found, "details_with_gold": 1,
                   "details_fully_covered": int(len(spans) == found)})


def evidence_metrics(coverage):
    return [
        {"sample_role": role, "detail": detail, "method": method, **counts,
         "span_recall": counts["retrieved_spans"] / counts["spans"]}
        for (role, detail, method), counts in sorted(coverage.items())
    ]


def select_s2_seed(run, results, seed):
    settings = json.loads((run / "config.json").read_bytes())
    if seed not in settings["seeds"]:
        raise ValueError(f"S2 seed {seed} was not planned for this run")
    seen = set()
    with (run / "attempts.jsonl").open(encoding="utf-8") as log:
        for line in log:
            row = json.loads(line)
            paper_id, criterion = row["case_id"], row["criterion"]
            if row["condition"] != "original" or row["seed"] != seed or paper_id not in results:
                continue
            key = paper_id, criterion
            if key in seen:
                raise ValueError(f"Duplicate S2 attempt for {key} at seed {seed}")
            seen.add(key)
            plain = results[paper_id]["llm"]["plain"]
            if criterion not in plain:
                raise ValueError(f"S2 attempt has no matching case in paper export: {key}")
            plain[criterion] = row
    expected = {(paper_id, criterion) for paper_id, result in results.items()
                for criterion in result["llm"]["plain"]}
    if seen != expected:
        raise ValueError(f"Incomplete S2 attempt log for seed {seed}")


def score(run, references, *, s2_seed=None):
    results = {item["paper_id"]: item for item in (
        json.loads(path.read_text(encoding="utf-8")) for path in (run / "papers").glob("*.json")
    )}
    if s2_seed is not None:
        select_s2_seed(run, results, s2_seed)
    seen, pairs, excluded = set(), defaultdict(list), Counter()
    coverage, citation_coverage = defaultdict(Counter), defaultdict(Counter)
    methods = {
        method for result in results.values()
        for method in (result["llm"] or {})
    }
    for line in references.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        paper_id, criterion, truth = row["paper_id"], row["criterion"], row["label"]
        key = paper_id, criterion
        if key in seen or criterion not in QUESTIONS or truth not in LABELS:
            raise ValueError(f"Duplicate or invalid reference {key}")
        seen.add(key)
        if paper_id not in results:
            raise ValueError(f"Missing completed run result for {paper_id}")
        result = results[paper_id]
        if any(row[field] != result[field] for field in ("scope", "pages_sha256")):
            raise ValueError(f"Reference input scope or page digest differs for {paper_id}")
        role = result["sample_role"]
        if truth == "UNCLEAR":
            excluded[role, criterion] += 1
        else:
            if result["s1"] is not None:
                pairs[role, criterion, "s1"].append((truth, result["s1"]["criteria"][criterion]))
            for method in sorted(methods):
                item = (result["llm"] or {}).get(method, {}).get(criterion, {})
                pairs[role, criterion, method].append((truth, item.get("label", "NO_PREDICTION")))

        spans = row.get("evidence", {})
        for detail, entries in spans.items():
            if detail not in DETAILS or not detail.startswith(criterion + "-") or not entries or any(
                type(span["page"]) is not int or span["page"] < 1
                or type(span["start"]) is not int or type(span["end"]) is not int
                or not 0 <= span["start"] < span["end"]
                for span in entries
            ):
                raise ValueError(f"Invalid evidence locations for {key} {detail}")
        for detail, entries in spans.items():
            for method, rankings in result["retrieval"].items():
                decision = (result["llm"] or {}).get(f"grounded_{method}", {}).get(criterion, {})
                ids = decision.get("context_passage_ids")
                if ids is None:
                    ids = [hit["passage_id"] for hit in rankings[detail]]
                add_evidence_count(coverage[role, detail, method], result["evidence"], ids, entries)
            for method, decisions in (result["llm"] or {}).items():
                if method != "plain":
                    ids = decisions[criterion].get("evidence", {}).get(detail, [])
                    add_evidence_count(citation_coverage[role, detail, method], result["evidence"], ids, entries)
    if not seen:
        raise ValueError("No frozen references to score")
    expected = {(paper_id, criterion) for paper_id in results for criterion in QUESTIONS}
    return {
        "references": len(seen),
        **({"s2_seed": s2_seed} if s2_seed is not None else {}),
        "unscored_run_paper_criterion_pairs": len(expected - seen),
        "unclear_references_excluded_from_classification": [
            {"sample_role": role, "criterion": criterion, "count": count}
            for (role, criterion), count in sorted(excluded.items())
        ],
        "classification": [
            {"sample_role": role, "criterion": criterion, "method": method, **classification_metrics(items)}
            for (role, criterion, method), items in sorted(pairs.items())
        ],
        "retrieval": evidence_metrics(coverage),
        "cited_evidence": evidence_metrics(citation_coverage),
    }


def score_lb_sentences(run, references):
    """Score annotated sentences keyed by paper ID, page digest and sentence ID."""
    labels = {"LIMITATION", "NON_LIMITATION"}
    papers, seen, matrix = {}, set(), Counter()
    for line in references.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        paper_id, sentence_id, label = row["paper_id"], row["sentence_id"], row["label"]
        key = paper_id, sentence_id
        if key in seen or label not in labels:
            raise ValueError(f"Duplicate or invalid L-b reference {key}")
        seen.add(key)
        if paper_id not in papers:
            if not isinstance(paper_id, str) or Path(paper_id).name != paper_id:
                raise ValueError(f"Invalid paper ID {paper_id!r}")
            result = json.loads((run / "papers" / f"{paper_id}.json").read_bytes())
            sentences = (result.get("s1") or {}).get("sentences")
            if sentences is None:
                raise ValueError(f"{paper_id} has no adapted L-b sentence predictions")
            papers[paper_id] = (result["pages_sha256"], {item["sentence_id"]: item["label"]
                                                       for item in sentences})
        digest, predictions = papers[paper_id]
        if row["pages_sha256"] != digest or sentence_id not in predictions:
            raise ValueError(f"Page digest or sentence ID differs for {key}")
        matrix[label, predictions[sentence_id]] += 1
    if not seen:
        raise ValueError("No L-b sentence references to score")
    positive, negative = "LIMITATION", "NON_LIMITATION"
    tp, fp, fn, tn = (matrix[positive, positive], matrix[negative, positive],
                      matrix[positive, negative], matrix[negative, negative])
    return {
        "annotated_sentences": len(seen), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--s2-seed", type=int, help="Score one logged S2 seed instead of the majority")
    parser.add_argument("--lb-sentences", action="store_true",
                        help="Score adapted L-b using JSONL rows with paper_id, pages_sha256, sentence_id and label")
    args = parser.parse_args()
    if args.lb_sentences and args.s2_seed is not None:
        parser.error("--lb-sentences cannot be combined with --s2-seed")
    try:
        result = (score_lb_sentences(args.run, args.references) if args.lb_sentences
                  else score(args.run, args.references, s2_seed=args.s2_seed))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
