"""Run automated reporting experiments over a manifest of prepared papers."""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError, URLError

from document import PILOT_CACHE, PILOT_MANIFEST, SCOPE, document_passages, full_document, load_manifest, read_pages
from document_analysis import DocumentAnalysis, load_parser
from limitations import GROUPS as LB_GROUPS
from llm import (LUNA_MODEL, LocalLLM, OpenAIResponses, evidence_prompt, evidence_response_format, grounded_prompt,
                 paired_contexts, paired_evidence_prompt, plain_prompt, validate_answer)
from retrieval import B, BATCH_SIZE, ENCODER, K1, MAX_TOKENS, QUERIES, REVISION, RRF_K, MiniLM, retrieve
from rules import DETAILS, QUESTIONS, classical_document

ROOT = Path(__file__).resolve().parent
RETRIEVAL_METHODS = {"s3-bm25": "bm25", "s3-hybrid": "hybrid"}
METHODS = ("s1", "s2", *RETRIEVAL_METHODS, "s4")
ENCODER_HASHES = {
    "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def llm_results(client, pages, rankings, by_id, methods, criteria=QUESTIONS):
    document = full_document(pages) if "s2" in methods else None
    results = {}
    for criterion in criteria:
        inputs = {}
        if document is not None:
            inputs["plain"] = plain_prompt(criterion, document), None
        if "s4" in methods:
            inputs["full_rubric"] = evidence_prompt(criterion, by_id)
        for name, hits in rankings.items():
            inputs[f"grounded_{name}"] = grounded_prompt(criterion, hits, by_id)
        for name, (prompt, allowed) in inputs.items():
            started = time.perf_counter()
            try:
                result = {"status": "ok", **client.classify(prompt, allowed)}
            except (OSError, URLError, ValueError, KeyError, IndexError, TypeError) as error:
                result = {"status": "error", "error": str(error)}
            result["input_characters"] = len(prompt)
            result["elapsed_seconds"] = round(time.perf_counter() - started, 4)
            results.setdefault(name, {})[criterion] = result
    return results


def paired_llm_results(client, rankings, passages, methods, criteria, profile, trace):
    aliases, blocks = paired_contexts(passages)
    arms = ["full_rubric"] if "s4" in methods else []
    arms.extend(f"grounded_{key}" for key in rankings)
    results = {}
    for method in arms:
        results[method] = {}
        for criterion in criteria:
            selected = None
            if method.startswith("grounded_"):
                ranking = rankings[method.removeprefix("grounded_")]
                selected = {hit["passage_id"] for detail, hits in ranking.items()
                            if detail.startswith(criterion + "-") for hit in hits}
            prompt, allowed, id_map = paired_evidence_prompt(criterion, aliases, blocks, selected)
            request = client.request_body(prompt, temperature=profile["temperature"], seed=profile["seed"])
            request["response_format"] = evidence_response_format(allowed)
            request = client.adapt_request(request)
            started = time.perf_counter()
            result = {"input_characters": len(prompt), "candidate_count": len(id_map)}
            if selected is not None:
                result["context_passage_ids"] = list(id_map.values())
            if profile.get("preview"):
                result["status"] = "preview"
                results[method][criterion] = result
                if trace:
                    trace(method, criterion, request, result)
                continue
            try:
                context_limit = profile.get("context_limit")
                if context_limit is not None:
                    input_tokens = client.count_chat_tokens(request["messages"])
                    result["preflight_prompt_tokens"] = input_tokens
                    if input_tokens + client.max_tokens > context_limit:
                        raise ValueError(f"{input_tokens} prompt tokens plus {client.max_tokens} output tokens "
                                         f"exceed the {context_limit}-token context")
                payload = client.complete(request, timeout=profile["timeout"])
                choice = payload["choices"][0]
                result.update(raw_response=choice["message"]["content"], finish_reason=choice.get("finish_reason"))
                if isinstance(payload.get("usage"), dict):
                    result["token_usage"] = {key: payload["usage"][key]
                                             for key in ("prompt_tokens", "completion_tokens")
                                             if type(payload["usage"].get(key)) is int}
                for field in ("provider_response_id", "provider_model"):
                    if field in payload:
                        result[field] = payload[field]
                if choice.get("finish_reason") == "refusal":
                    raise ValueError("Model refused the request")
                if choice.get("finish_reason") == "length":
                    raise ValueError("LLM output reached the configured token limit")
                if payload.get("truncated") or (payload.get("timings") or {}).get("truncated"):
                    raise ValueError("Server truncated the input")
                parsed = validate_answer(result["raw_response"], allowed)
                result.update(status="ok", label=parsed["label"], evidence={
                    key: [id_map[alias] for alias in ids] for key, ids in parsed["evidence"].items()
                })
                if parsed["label"] in {"ABSENT", "NOT_APPLICABLE"} and any(parsed["evidence"].values()):
                    result["review_flag"] = "Negative or inapplicable verdict with supporting evidence IDs"
            except HTTPError as error:
                with error:
                    result.update(status="error", error=str(error), server_error=error.read(4096).decode(errors="replace"))
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                result.update(status="error", error=str(error))
            result["elapsed_seconds"] = round(time.perf_counter() - started, 4)
            results[method][criterion] = result
            if trace:
                trace(method, criterion, request, result)
    return results


def analyze(paper, pages, cache_hash, top_k, encoder, client, methods, criteria=QUESTIONS,
            profile=None, trace=None, stride_words=70, *, lb_parser=None, lb_disabled=(),
            inspect_facts=False, inspect_artifacts=False, inspect_experiments=False, inspect_human_studies=False):
    selected_rankers = [ranker for method, ranker in RETRIEVAL_METHODS.items() if method in methods]
    document = DocumentAnalysis(paper.paper_id, pages, lb_parser, stride_words=stride_words) if "s1" in methods else None
    passages = ()
    if document is not None:
        passages = document.passages
    elif "s4" in methods or selected_rankers:
        passages = list(document_passages(pages, stride_words=stride_words))
    by_id = {passage.passage_id: passage for passage in passages}
    s1, s1_seconds = None, 0
    sentence_evidence = {}
    if document is not None:
        started = time.perf_counter()
        s1 = classical_document(document, lb_disabled=lb_disabled)
        if "sentences" in s1:
            retained = {hit["sentence_id"] for hit in s1["details"]["L-b"]["evidence"]}
            for row in s1["sentences"]:
                key = row["sentence_id"]
                if key in retained:
                    sentence_evidence[key] = {
                        "passage_id": key, **row["spans"][0], "spans": row["spans"],
                        "section": row["section"], "kind": "sentence", "text": row["text"],
                    }
        s1_seconds = time.perf_counter() - started
    rankings, retrieval_seconds = {}, 0
    if selected_rankers:
        started = time.perf_counter()
        computed = retrieve(passages, top_k, encoder)
        rankings = {name: computed[name] for name in selected_rankers}
        retrieval_seconds = time.perf_counter() - started
    llm = None
    if client:
        llm = (paired_llm_results(client, rankings, by_id, methods, criteria, profile, trace)
               if profile else llm_results(client, pages, rankings, by_id, methods, criteria))
    used = {
        hit["passage_id"] for hits in (s1 or {}).get("details", {}).values() for hit in hits["evidence"]
    } | {
        hit["passage_id"] for method in rankings.values() for hits in method.values() for hit in hits
    } | {
        passage_id for results in (llm or {}).values() for result in results.values()
        for ids in result.get("evidence", {}).values() for passage_id in ids
    }
    result = {
        "paper_id": paper.paper_id,
        "sample_role": paper.sample_role,
        "scope": SCOPE,
        "pages_sha256": cache_hash,
        "unmasked_pages": len(pages),
        "empty_unmasked_pages": sum(not page["text"].strip() for page in pages),
        "passage_count": len(passages),
        "s1_seconds": round(s1_seconds, 4),
        "retrieval_seconds": round(retrieval_seconds, 4),
        "s1": s1,
        "retrieval": rankings,
        "llm": llm,
        "evidence": {key: sentence_evidence[key] if key in sentence_evidence else asdict(by_id[key])
                     for key in sorted(used)},
    }
    if inspect_facts or inspect_experiments or inspect_human_studies:
        if document is None or document.parser is None:
            raise ValueError("Methodology facts require adapted S1")
        result["methodology_facts"] = document.methodology_facts
    if inspect_experiments:
        result["experiment_diagnostics"] = {key: value for key, value in document.experiment_diagnostics.items()
                                            if key != "artifact_diagnostics"}
        result["artifact_diagnostics"] = document.experiment_diagnostics["artifact_diagnostics"]
    elif inspect_artifacts:
        if document is None or document.parser is None:
            raise ValueError("Artifact diagnostics require adapted S1")
        result["artifact_diagnostics"] = document.artifact_diagnostics
    if inspect_human_studies:
        result["human_study_diagnostics"] = document.human_study_diagnostics
    return result


def summarize(results, failures, settings):
    rules = {key: Counter() for key in DETAILS}
    criteria = {key: Counter() for key in QUESTIONS}
    overlap = {key: [] for key in DETAILS}
    model_counts = {}
    for result in results:
        s1 = result["s1"] or {}
        for key, entry in s1.get("details", {}).items():
            rules[key][entry["status"]] += 1
        for key, label in s1.get("criteria", {}).items():
            criteria[key][label] += 1
        for method, entries in (result["llm"] or {}).items():
            model_counts.setdefault(method, Counter()).update(entry["status"] for entry in entries.values())
        if {"bm25", "hybrid"} <= result["retrieval"].keys():
            for key, hits in result["retrieval"]["hybrid"].items():
                hybrid = {hit["passage_id"] for hit in hits}
                lexical = {hit["passage_id"] for hit in result["retrieval"]["bm25"][key]}
                if hybrid | lexical:
                    overlap[key].append(len(hybrid & lexical) / len(hybrid | lexical))
    return {
        "settings": settings,
        "paper_count": len(results),
        "paper_ids": [result["paper_id"] for result in results],
        "sample_roles": dict(Counter(result["sample_role"] for result in results)),
        "input_failures": failures,
        "s1_detail_counts": rules,
        "s1_criterion_counts": criteria,
        "mean_candidate_jaccard_bm25_vs_hybrid": {
            key: round(sum(values) / len(values), 3) for key, values in overlap.items() if values
        },
        "llm_attempts": model_counts,
        "llm_status": ("preview_only" if settings.get("llm", {}).get("preview")
                       else "executed" if model_counts else "no_generative_endpoint_used"),
        "reference_status": "no_frozen_reference_scored",
        "runtime_seconds": {
            "s1_total": round(sum(result["s1_seconds"] for result in results), 3),
            "retrieval_total": round(sum(result["retrieval_seconds"] for result in results), 3),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PILOT_MANIFEST)
    parser.add_argument("--cache-root", type=Path, default=PILOT_CACHE)
    parser.add_argument("--role", action="append", default=[], help="Select a sample role. Repeat to combine roles.")
    parser.add_argument("--paper-id", action="append", default=[], help="Select a paper within the manifest")
    parser.add_argument("--criterion", choices=QUESTIONS, action="append", help="Select an LLM question")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--method", choices=METHODS, action="append",
                        help="Run a method independently. Repeat to run several.")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Run selected S3 rankers without LLM generation.")
    parser.add_argument("--top-k", type=int, default=3, help="Maximum retrieved passages per reporting detail")
    parser.add_argument("--dense-model-dir", type=Path, help="Directory holding the pinned ONNX model and tokenizer")
    parser.add_argument("--openai", action="store_true", help="Use OpenAI Responses for paired S3/S4")
    parser.add_argument("--preview", action="store_true", help="Write exact OpenAI request bodies without calling the API")
    parser.add_argument("--llm-url", help="Local chat-completions endpoint")
    parser.add_argument("--llm-model", help="Local model identifier, including the revision where possible")
    parser.add_argument("--llm-max-tokens", type=int, default=384)
    parser.add_argument("--paired-rubric", action="store_true", help="Use matched S4 and S3 prompt and JSON schema")
    parser.add_argument("--passage-stride", type=int, choices=(70, 90), default=70)
    parser.add_argument("--lb-mode", choices=("adapted", "legacy"), default="adapted")
    parser.add_argument("--lb-disable", choices=LB_GROUPS, action="append", default=[],
                        help="Disable one L-b rule group for an ablation. Repeat to combine groups.")
    parser.add_argument("--inspect-facts", action="store_true", help="Export methodological facts from adapted S1")
    parser.add_argument("--inspect-artifacts", action="store_true",
                        help="Export experimental D-a/D-b evidence and the linked methodology facts")
    parser.add_argument("--inspect-experiments", action="store_true",
                        help="Export experimental E-a–E-c evidence and refined D-a/D-b links")
    parser.add_argument("--inspect-human-studies", action="store_true",
                        help="Export experimental H-a evidence for human studies and instructions")
    parser.add_argument("--llm-seed", type=int, default=11)
    parser.add_argument("--llm-temperature", type=float, default=0)
    parser.add_argument("--llm-timeout", type=int, default=900)
    parser.add_argument("--llm-context-limit", type=int, help="Preflight paired prompts with llama.cpp tokenization")
    parser.add_argument("--llm-runtime", help="Record the local server and model configuration")
    args = parser.parse_args()
    if args.top_k < 1 or args.llm_max_tokens < 1:
        parser.error("Passage and output token limits must be positive")
    if args.openai and (args.llm_url or not args.paired_rubric or args.llm_context_limit is not None):
        parser.error("--openai requires --paired-rubric and supports neither --llm-url nor local token preflight")
    if args.preview and not args.openai:
        parser.error("--preview requires --openai")
    if args.openai:
        args.llm_model = args.llm_model or LUNA_MODEL
    has_llm = bool(args.openai or args.llm_url)
    if not args.openai and bool(args.llm_url) != bool(args.llm_model):
        parser.error("--llm-url and --llm-model must be supplied together")
    if args.retrieval_only and has_llm:
        parser.error("--retrieval-only cannot be combined with an LLM endpoint")
    methods = set(args.method or ("s1", "s3-bm25"))
    if args.lb_disable and ("s1" not in methods or args.lb_mode != "adapted"):
        parser.error("--lb-disable requires adapted S1")
    if args.inspect_facts and ("s1" not in methods or args.lb_mode != "adapted"):
        parser.error("--inspect-facts requires adapted S1")
    if args.inspect_artifacts and ("s1" not in methods or args.lb_mode != "adapted"):
        parser.error("--inspect-artifacts requires adapted S1")
    if args.inspect_experiments and ("s1" not in methods or args.lb_mode != "adapted"):
        parser.error("--inspect-experiments requires adapted S1")
    if args.inspect_human_studies and ("s1" not in methods or args.lb_mode != "adapted"):
        parser.error("--inspect-human-studies requires adapted S1")
    if not args.method:
        if args.dense_model_dir:
            methods.add("s3-hybrid")
        if args.llm_url:
            methods.add("s2")
    selected_rankers = methods & RETRIEVAL_METHODS.keys()
    if args.paired_rubric and (not has_llm or "s2" in methods or not (selected_rankers or "s4" in methods)):
        parser.error("--paired-rubric requires an LLM and S3 or S4. Run plain S2 separately.")
    if args.llm_timeout < 1 or not 0 <= args.llm_temperature <= 2:
        parser.error("Provide a positive timeout and a temperature in [0, 2]")
    if args.llm_context_limit is not None and (not args.paired_rubric or args.llm_context_limit <= args.llm_max_tokens):
        parser.error("--llm-context-limit requires paired mode and room for the output budget")
    if args.retrieval_only and not selected_rankers:
        parser.error("--retrieval-only requires a selected S3 method")
    if "s3-hybrid" in methods and not args.dense_model_dir:
        parser.error("--method s3-hybrid requires --dense-model-dir")
    if not has_llm and (methods & {"s2", "s4"} or (args.method and selected_rankers and not args.retrieval_only)):
        parser.error("Selected methods require --llm-url and --llm-model. Use --retrieval-only for S3 ranking diagnostics.")
    if args.output.exists():
        parser.error("Choose a new output directory")

    try:
        papers = load_manifest(args.manifest, args.cache_root, args.role)
        if args.paper_id:
            unknown = set(args.paper_id) - {paper.paper_id for paper in papers}
            if unknown:
                raise ValueError(f"Unknown or filtered paper IDs: {', '.join(sorted(unknown))}")
            papers = [paper for paper in papers if paper.paper_id in args.paper_id]
        criteria = tuple(dict.fromkeys(args.criterion or QUESTIONS))
        profile = ({"temperature": args.llm_temperature, "seed": args.llm_seed, "timeout": args.llm_timeout,
                    "context_limit": args.llm_context_limit, "preview": args.preview}
                   if args.paired_rubric else None)
        settings = {
            "scope": SCOPE,
            "python": platform.python_version(),
            "manifest_sha256": sha256(args.manifest),
            "role_filter": args.role,
            "paper_filter": args.paper_id,
            "llm_criteria": list(criteria),
            "methods": [method for method in METHODS if method in methods],
            "top_k_per_detail": args.top_k,
            "chunk_words": 90,
            "stride_words": args.passage_stride,
            "bm25": {"k1": K1, "b": B, "queries": QUERIES},
            "source_sha256": {file.name: sha256(file) for file in sorted(ROOT.glob("*.py"))},
        }
        lb_parser = None
        if "s1" in methods:
            settings["lb"] = {"mode": args.lb_mode, "disabled": sorted(set(args.lb_disable))}
            if args.inspect_facts or args.inspect_artifacts or args.inspect_experiments or args.inspect_human_studies:
                settings["methodology_facts"] = True
            if args.inspect_artifacts or args.inspect_experiments:
                settings["artifact_diagnostics"] = True
            if args.inspect_experiments:
                settings["experiment_diagnostics"] = True
            if args.inspect_human_studies:
                settings["human_study_diagnostics"] = True
            if args.lb_mode == "adapted":
                lb_parser = load_parser()
                settings["lb"].update(spacy=version("spacy"), model=lb_parser.meta["name"],
                                      model_version=lb_parser.meta["version"])
        encoder = None
        if "s3-hybrid" in methods:
            for name, digest in ENCODER_HASHES.items():
                if sha256(args.dense_model_dir / name) != digest:
                    raise ValueError(f"{name} does not match the pinned encoder revision")
            encoder = MiniLM(args.dense_model_dir)
            settings["hybrid"] = {
                "encoder": ENCODER, "revision": REVISION, "encoder_max_tokens": MAX_TOKENS,
                "encoder_batch_size": BATCH_SIZE, "rrf_k": RRF_K,
                "rank_depth_per_channel": max(20, args.top_k * 4),
                "packages": {name: version(name) for name in ("numpy", "onnxruntime", "tokenizers")},
            }

        client = None
        if has_llm and methods - {"s1"}:
            client = (OpenAIResponses(args.llm_model, args.llm_max_tokens, preview=args.preview)
                      if args.openai else LocalLLM(args.llm_url, args.llm_model, args.llm_max_tokens))
            settings["llm"] = {
                "model": args.llm_model, "temperature": 0, "max_output_tokens": args.llm_max_tokens,
                "input_truncation": "none in runner",
            }
            if profile:
                settings["llm"].update(profile, prompt_profile="paired_rubric_v1", runtime=args.llm_runtime)
            if args.openai:
                settings["llm"].update(provider="OpenAI Responses", reasoning_effort="none", store=False)
                settings["llm"].pop("seed", None)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))

    paper_output = args.output / "papers"
    paper_output.mkdir(parents=True)
    results, failures, hashes = [], [], {}
    trace_path = args.output / "requests.jsonl"
    for paper in papers:
        def trace(method, criterion, request, result):
            with trace_path.open("a", encoding="utf-8") as stream:
                print(json.dumps({"paper_id": paper.paper_id, "method": method, "criterion": criterion,
                                  "request": request, "result": result}, ensure_ascii=False), file=stream)
            print(f"{paper.paper_id} {method}/{criterion}: {result.get('label', result.get('error', result['status']))}", flush=True)

        try:
            pages, digest = read_pages(paper.cache_path)
            if digest in hashes:
                raise ValueError(f"Cached text duplicates {hashes[digest]}")
            hashes[digest] = paper.paper_id
            result = analyze(paper, pages, digest, args.top_k, encoder, client, methods, criteria,
                             profile, trace, args.passage_stride, lb_parser=lb_parser, lb_disabled=args.lb_disable,
                             inspect_facts=args.inspect_facts or args.inspect_artifacts,
                             inspect_artifacts=args.inspect_artifacts, inspect_experiments=args.inspect_experiments,
                             inspect_human_studies=args.inspect_human_studies)
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append({"paper_id": paper.paper_id, "sample_role": paper.sample_role, "error": str(error)})
            continue
        write_json(paper_output / f"{paper.paper_id}.json", result)
        results.append(result)
        print(f"{paper.paper_id} [{paper.sample_role}]: {result['passage_count']} passages", flush=True)

    summary = summarize(results, failures, settings)
    write_json(args.output / "summary.json", summary)
    print(f"{len(results)}/{len(papers)} papers processed. Summary: {args.output / 'summary.json'}")
    return int(bool(failures or any(counts["error"] for counts in summary["llm_attempts"].values())))


if __name__ == "__main__":
    sys.exit(main())
