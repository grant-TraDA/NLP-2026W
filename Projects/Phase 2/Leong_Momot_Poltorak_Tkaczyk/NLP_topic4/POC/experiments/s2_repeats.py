"""Run paired, seeded repetitions of the plain S2 classifier."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import time

from document import PILOT_CACHE, PILOT_MANIFEST, SCOPE, full_document, load_manifest, read_pages
from llm import LocalLLM, plain_prompt, validate_answer
from rules import QUESTIONS

SEEDS = (11, 22, 33, 44, 55)
TEMPERATURE = 0.2
ROOT = Path(__file__).resolve().parent
JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.+?)\r?\n```", re.IGNORECASE | re.DOTALL)
REQUEST_TIMEOUT = 600


@dataclass(frozen=True)
class Case:
    case_id: str
    role: str
    criterion: str
    documents: dict[str, str]
    expected: dict[str, str]
    pages_sha256: str | None = None


def real_cases(manifest, cache_root, roles, paper_ids, criteria, compare_order):
    papers = load_manifest(manifest, cache_root, roles)
    missing = set(paper_ids) - {paper.paper_id for paper in papers}
    if missing:
        raise ValueError(f"Unknown or filtered paper IDs: {', '.join(sorted(missing))}")
    hashes = {}
    for paper in papers:
        if paper_ids and paper.paper_id not in paper_ids:
            continue
        pages, digest = read_pages(paper.cache_path)
        if digest in hashes:
            raise ValueError(f"{paper.paper_id} duplicates {hashes[digest]}")
        hashes[digest] = paper.paper_id
        documents = {"original": full_document(pages)}
        if compare_order:
            documents["reversed"] = full_document(reversed(pages))
        for criterion in criteria:
            yield Case(paper.paper_id, paper.sample_role, criterion, documents, {}, digest)


def controlled_cases(criteria):
    """Move the same decisive sentence, then replace it with a neutral sentence."""
    filler = (
        "We compare two document classifiers. The data are divided into 80% training, "
        "10% validation and 10% test. Each classifier is trained on the training set "
        "for five epochs and evaluated once on the test set. The final batch size is "
        "32 and the final learning rate is 0.001."
    )
    examples = {
        "L": (
            "We report results on English news. We compare two classifiers and summarize their aggregate scores.",
            "Because we only evaluate on English news, we cannot establish whether the results generalize to other languages or domains.",
            "The results section presents the aggregate scores.",
            "ABSENT",
        ),
        "E": (
            filler,
            "We selected the final configuration by searching batch sizes 16 and 32 and learning rates 0.001 and 0.01 on the validation set.",
            "The final configuration is the one used to obtain the reported results.",
            "PARTIAL",
        ),
    }
    for criterion, (body, evidence, neutral, expected_without) in examples.items():
        if criterion in criteria:
            yield Case(
                f"controlled-{criterion}", "controlled", criterion,
                {
                    "evidence-first": f"{evidence}\n\n{body}",
                    "evidence-last": f"{body}\n\n{evidence}",
                    "evidence-removed": f"{body}\n\n{neutral}",
                },
                {"evidence-first": "COMPLETE", "evidence-last": "COMPLETE",
                 "evidence-removed": expected_without},
            )


def position_cases():
    """Keep the other paragraphs fixed while moving one decisive passage."""
    overview = "We benchmark two document classifiers on English-language news articles."
    evidence = (
        "The benchmark annotates topic but does not measure source accuracy. "
        "Our results therefore cannot establish whether either classifier can identify misinformation."
    )
    categories = (
        "politics", "business", "science", "education", "sports", "health", "culture", "technology",
    )
    paragraphs = [
        f"Batch {number}. The batch contains {320 + number * 17} records from the {category} desk. "
        "We assign an inventory identifier to each record, archive its headline and article body, "
        "and log the count for the corresponding desk in the evaluation table."
        for number, category in enumerate(categories * 4, start=1)
    ]
    positions = {"evidence-first": 0, "evidence-middle": len(paragraphs) // 2, "evidence-last": len(paragraphs)}
    documents = {
        name: "\n\n".join([overview, *paragraphs[:index], evidence, *paragraphs[index:]])
        for name, index in positions.items()
    }
    return [Case("controlled-L-position", "controlled", "L", documents,
                 dict.fromkeys(documents, "COMPLETE"))]


def digest_json(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def attempt(client, request, timeout):
    started = time.perf_counter()
    row = {}
    try:
        payload = client.complete(request, timeout=timeout)
        choice = payload["choices"][0]
        row.update(raw_response=choice["message"]["content"], finish_reason=choice.get("finish_reason"))
        usage = payload.get("usage")
        if isinstance(usage, dict):
            row["token_usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens")
                                  if type(usage.get(key)) is int and usage[key] >= 0}
        if choice.get("finish_reason") == "length":
            raise ValueError("LLM output reached the configured token limit")
        raw = row["raw_response"]
        if not isinstance(raw, str):
            raise ValueError("Missing text in the model response")
        raw = raw.strip()
        fenced = JSON_FENCE.fullmatch(raw)
        row["response_format"] = "markdown-fenced" if fenced else "plain"
        row.update(status="ok", **validate_answer(fenced[1] if fenced else raw, None))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        row.update(status="error", error=str(error))
    row["elapsed_seconds"] = round(time.perf_counter() - started, 4)
    return row


def summarize_votes(rows, seeds):
    votes = Counter(row["label"] for row in rows if row["status"] == "ok")
    winner, count = votes.most_common(1)[0] if votes else (None, 0)
    return {
        "votes": dict(votes),
        "valid": sum(votes.values()),
        "attempted": len(rows),
        "unanimous": count == len(seeds),
        "consensus": winner if count > len(seeds) / 2 else None,
    }


def summarize_cases(cases, entries, seeds):
    """Use matched seeds for order and removal contrasts; keep failures visible."""
    counts = defaultdict(Counter)
    details = []
    for case in cases:
        key = case.case_id, case.criterion
        conditions = {}
        for name in case.documents:
            rows = [entries[(*key, name, seed)] for seed in seeds]
            summary = summarize_votes(rows, seeds)
            stat = counts[(case.role, case.criterion, name)]
            stat.update(cases=1, attempts=len(rows), errors=len(rows) - summary["valid"],
                        markdown_wrapped=sum(row.get("response_format") == "markdown-fenced" for row in rows),
                        unanimous=int(summary["unanimous"]), majority=int(summary["consensus"] is not None))
            if name in case.expected:
                stat.update(expected_attempts=len(rows),
                            correct=sum(row.get("label") == case.expected[name] for row in rows))
            conditions[name] = {**summary, "seeds": [
                {key: row.get(key) for key in ("seed", "status", "label", "response_format")}
                for row in rows
            ]}
        names = list(conditions)
        pairs = {}
        for left, right in zip(names, names[1:]):
            stat = Counter(planned=len(seeds), valid=0, changed=0)
            for a, b in zip(conditions[left]["seeds"], conditions[right]["seeds"]):
                if a["status"] == b["status"] == "ok":
                    stat.update(valid=1, changed=int(a["label"] != b["label"]))
                if case.expected:
                    stat["both_correct"] += int(a["label"] == case.expected[left]
                                                and b["label"] == case.expected[right])
            pairs[f"{left} → {right}"] = dict(stat)
        details.append({"case_id": case.case_id, "sample_role": case.role, "criterion": case.criterion,
                        "pages_sha256": case.pages_sha256, "conditions": conditions,
                        "expected": case.expected, "pairs": pairs})
    return {
        "groups": [{"role": role, "criterion": criterion, "condition": name, **stats}
                   for (role, criterion, name), stats in sorted(counts.items())],
        "cases": details,
    }


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def run_experiment(client, cases, output, *, seeds=SEEDS, temperature=TEMPERATURE,
                   timeout=REQUEST_TIMEOUT, runtime, resume=False):
    if not cases or len(seeds) < 3 or len(set(seeds)) != len(seeds) or not 0 <= temperature <= 2:
        raise ValueError("Need cases, at least three distinct seeds and a temperature in [0, 2]")
    if timeout < 1 or not runtime.strip():
        raise ValueError("Need a positive request timeout and a runtime description")
    requests = {}
    for case in cases:
        for name, document in case.documents.items():
            key = case.case_id, case.criterion, name
            if key in requests:
                raise ValueError(f"Duplicate condition: {key}")
            template = client.request_body(plain_prompt(case.criterion, document), temperature=temperature)
            requests[key] = template
    config = {
        "model": client.model, "temperature": temperature, "max_output_tokens": client.max_tokens,
        "seeds": list(seeds), "runtime": runtime, "python": platform.python_version(),
        "request_timeout_seconds": timeout,
        "scope": SCOPE, "input_truncation": "none in runner",
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("s2_repeats.py", "llm.py", "rules.py", "document.py")},
        "inputs": [{"case_id": key[0], "criterion": key[1], "condition": key[2],
                    "request_sha256": digest_json(template)} for key, template in requests.items()],
        "cases": [{"case_id": case.case_id, "role": case.role, "criterion": case.criterion,
                   "pages_sha256": case.pages_sha256, "expected": case.expected} for case in cases],
    }
    config_path = output / "config.json"
    log_path = output / "attempts.jsonl"
    entries = {}
    if resume:
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError("Saved configuration differs. Use the same settings or a new output directory.")
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                key = row["case_id"], row["criterion"], row["condition"], row["seed"]
                if key in entries or key[:3] not in requests or key[3] not in seeds:
                    raise ValueError(f"Unexpected or duplicate logged attempt: {key}")
                entries[key] = row
    else:
        output.mkdir(parents=True)
        write_json(config_path, config)
        write_json(output / "requests.json", [
            {"case_id": key[0], "criterion": key[1], "condition": key[2], "request_template": template}
            for key, template in requests.items()
        ])
    total = len(requests) * len(seeds)
    with log_path.open("a", encoding="utf-8") as log:
        for key, template in requests.items():
            for seed in seeds:
                if (*key, seed) in entries:
                    continue
                row = {"case_id": key[0], "criterion": key[1], "condition": key[2], "seed": seed,
                       **attempt(client, {**template, "seed": seed}, timeout)}
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                entries[(*key, seed)] = row
            print(f"{len(entries)}/{total} · {' / '.join(key)}", flush=True)

    summary = {"configuration": config, **summarize_cases(cases, entries, seeds)}
    write_json(output / "summary.json", summary)
    for case in cases:
        if case.pages_sha256 is None:
            continue
        paper_dir = output / "papers"
        paper_dir.mkdir(exist_ok=True)
        paper_path = paper_dir / f"{case.case_id}.json"
        paper = json.loads(paper_path.read_bytes()) if paper_path.exists() else {
            "paper_id": case.case_id, "sample_role": case.role, "scope": SCOPE,
            "pages_sha256": case.pages_sha256, "s1": None, "retrieval": {}, "llm": {"plain": {}},
        }
        rows = [entries[(case.case_id, case.criterion, "original", seed)] for seed in seeds]
        vote = summarize_votes(rows, seeds)
        if vote["consensus"] is not None:
            decision = {"status": "ok", "label": vote["consensus"]}
        elif vote["valid"]:
            decision = {"status": "abstained", "label": "UNCLEAR"}
        else:
            decision = {"status": "error", "error": "No valid response"}
        paper["llm"]["plain"][case.criterion] = {**vote, **decision}
        write_json(paper_path, paper)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PILOT_MANIFEST)
    parser.add_argument("--cache-root", type=Path, default=PILOT_CACHE)
    parser.add_argument("--role", action="append", default=[])
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--criterion", choices=QUESTIONS, action="append")
    parser.add_argument("--suite", choices=("both", "real", "controlled", "position"), default="both")
    parser.add_argument("--original-only", action="store_true", help="Skip reversed page order for real papers")
    parser.add_argument("--llm-url", required=True, help="Local chat-completions endpoint")
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--runtime", required=True, help="Record server build, model revision/digest, quantisation and context")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--llm-max-tokens", type=int, default=384)
    parser.add_argument("--request-timeout", type=int, default=REQUEST_TIMEOUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.llm_max_tokens < 1:
        parser.error("--llm-max-tokens must be positive")
    criteria = tuple(dict.fromkeys(args.criterion or QUESTIONS))
    cases = []
    try:
        if args.suite in {"both", "controlled"}:
            cases.extend(controlled_cases(criteria))
        if args.suite == "position" and "L" in criteria:
            cases.extend(position_cases())
        if args.suite in {"both", "real"}:
            cases.extend(real_cases(args.manifest, args.cache_root, args.role, args.paper_id, criteria,
                                    not args.original_only))
        client = LocalLLM(args.llm_url, args.llm_model, args.llm_max_tokens)
        result = run_experiment(client, cases, args.output, seeds=args.seed or SEEDS,
                                temperature=args.temperature, timeout=args.request_timeout,
                                runtime=args.runtime, resume=args.resume)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return int(any(group["errors"] for group in result["groups"]))


if __name__ == "__main__":
    raise SystemExit(main())
