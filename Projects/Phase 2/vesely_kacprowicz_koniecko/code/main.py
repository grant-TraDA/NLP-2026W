"""Proof of concept for the textual configuration (proposal section 4).

    corpus -> passages (<=256 words, overlap 32) -> BM25 -> shared top-5
           -> B1 classical / B2 plain RAG / B2+conf / G0 / G2 / G3

Retrieval runs once and is written to outputs/; every arm reads that one run,
so the arms differ only in what they do after retrieval. G2 and G3 write
their own per-query score files (src/reader.py, src/judge.py); G1 is still
post-hoc only, computed from those plus B1/B2 in src/protocol.py. G0 (the
query-only control) and B2+conf (verbalised confidence) are the other two
arms of the proposal's table; `support` is not an arm but the label behind
the primary metric.

    python main.py --limit 20                   # retrieval + B1
    python main.py --limit 5 --arms b1,b2       # add the RAG control
    python main.py --arms g2                    # add the small-reader gate
    python main.py --arms b2,g3 --backend local # share one generator load
    python main.py --arms b2,support --backend local  # + the primary metric's label
    python main.py --corpus course_files        # once the PDFs are authorised
"""

import argparse

import config
from src import corpus as corpus_module
from src.baselines import run_b1
from src.passages import build_passages
from src.cached_run import CACHES
from src.retrieval import BM25Index, retrieval_quality, retrieve_run, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=config.CORPUS, choices=config.CORPORA)
    parser.add_argument("--subset", default=config.VIDORE_SUBSET)
    parser.add_argument("--language", default=config.VIDORE_QUERY_LANGUAGE)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="number of queries; omit for all of them. A limited run tags its "
        "output files so it cannot overwrite a full run",
    )
    parser.add_argument(
        "--retriever",
        default="bm25",
        choices=("bm25",) + tuple(CACHES),
        help="bm25 = textual configuration (primary); colpali = the visual "
        "configuration of the plan; nemotron = a second cached run, off-plan",
    )
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument(
        "--arms",
        default="b1",
        help="comma-separated: b1,b2,bconf,g0,g2,g3,support",
    )
    parser.add_argument("--seed", type=int, default=config.GENERATOR_SEEDS[0])
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument(
        "--api-model",
        default=config.API_MODEL,
        help="model slug for --backend api; config.API_MODEL names the model "
        "the proposal specifies, which no provider currently serves",
    )
    parser.add_argument(
        "--backend",
        default=config.GENERATOR_BACKEND,
        choices=("local", "api"),
        help="local = the canonical path (needs a GPU for the 4-bit load); "
        "api = an OpenAI-compatible endpoint, refused for the course corpus",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="load the generator unquantised (needs more than 4 GB of VRAM)",
    )
    return parser.parse_args()


def load_queries(args):
    """Questions for the chosen corpus.

    The course corpus takes its questions from the annotated question set; it
    has none yet, which is why the proof of concept runs on the fallback.
    """
    if args.corpus == "vidore_v3":
        return corpus_module.load_vidore_queries(
            subset=args.subset, language=args.language, limit=args.limit
        )
    from src.questions import load_questions

    questions = load_questions()
    items = questions.get("items", [])[: args.limit]
    return [{"query_id": item["id"], "text": item["question"]} for item in items]


def _read_b2(path):
    """B2's answers for one seed, read back when they were not just produced."""
    import json

    if not path.exists():
        raise SystemExit(
            f"missing {path.name}; this arm scores B2's answers, so run --arms b2 "
            f"at this seed first (or in the same call)"
        )
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    args = parse_args()
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = [arm.strip().lower() for arm in args.arms.split(",") if arm.strip()]
    tag = args.corpus if args.corpus != "vidore_v3" else f"vidore_{args.subset}"
    if args.limit:
        tag = f"{tag}_n{args.limit}"

    units = (
        corpus_module.load_vidore(args.subset)
        if args.corpus == "vidore_v3"
        else corpus_module.load_course_files()
    )
    passages = build_passages(units)
    # The index is built in both configurations: in the visual one it does not
    # retrieve, but its IDF weights B1's sentence selection, so B1 behaves
    # identically whichever retriever supplied the pages.
    index = BM25Index(passages)

    queries = load_queries(args)
    if not queries:
        print("no questions available for this corpus, nothing to run")
        return 1

    run_path = config.OUTPUT_DIR / f"retrieval_{tag}_{args.retriever}_top{args.top_k}.jsonl"
    if args.retriever in CACHES:
        # ViDoRe caches are tracked in git; a course cache is built from the
        # slides on the GPU host by scripts/build_visual_cache.py.
        from src.cached_run import CachedRun
        from src.cached_run import retrieve_run as retrieve_cached

        run = retrieve_cached(
            CachedRun(args.retriever, args.subset, corpus=args.corpus),
            queries,
            k=args.top_k,
            path=run_path,
            units=units,
        )
    else:
        run = retrieve_run(index, queries, k=args.top_k, path=run_path)

    if args.corpus == "vidore_v3":
        quality = retrieval_quality(
            run, corpus_module.load_vidore_qrels(args.subset), k=args.top_k
        )
        if quality:
            summary = ", ".join(
                f"{key} {value:.3f}" if isinstance(value, float) else f"{key} {value}"
                for key, value in quality.items()
            )
            print(f"retrieval sanity check (not a proposal metric): {summary}")

    if "b1" in arms:
        rows = run_b1(run, idf=index.idf)
        write_jsonl(config.OUTPUT_DIR / f"answers_B1_{tag}_{args.retriever}.jsonl", rows)

    if "g2" in arms:
        from src.reader import Reader, run_g2

        reader = Reader(device=args.device)
        rows = run_g2(run, reader)
        write_jsonl(config.OUTPUT_DIR / f"scores_G2_{tag}_{args.retriever}.jsonl", rows)

    generator = None
    if arms and {"b2", "g3", "g0", "support", "bconf"} & set(arms):
        from src.baselines import make_generator

        kwargs = (
            {"model": args.api_model}
            if args.backend == "api"
            else {"load_4bit": not args.no_4bit, "device": args.device}
        )
        generator = make_generator(args.backend, corpus=args.corpus, **kwargs)

    b2_path = (
        config.OUTPUT_DIR
        / f"answers_B2_{tag}_{args.retriever}_{args.backend}_seed{args.seed}.jsonl"
    )
    b2_rows = None
    if "b2" in arms:
        from src.baselines import run_b2

        b2_rows = run_b2(run, generator, seed=args.seed)
        write_jsonl(b2_path, b2_rows)

    if "g3" in arms:
        from src.judge import run_g3

        rows = run_g3(run, generator)
        write_jsonl(
            config.OUTPUT_DIR / f"scores_G3_{tag}_{args.retriever}_{args.backend}.jsonl",
            rows,
        )

    if "g0" in arms:
        from src.judge import run_g0

        rows = run_g0(run, generator)
        # No passage enters a G0 prompt, so the file carries no retriever in
        # its name: the control is the same for every retrieval configuration.
        write_jsonl(config.OUTPUT_DIR / f"scores_G0_{tag}.jsonl", rows)

    if "bconf" in arms:
        # B2+conf needs B2's own answers for this seed, exactly as the
        # support judge does; the loader below is shared by both.
        from src.confidence import run_confidence

        b2_rows = b2_rows if b2_rows is not None else _read_b2(b2_path)
        rows = run_confidence(run, b2_rows, generator, seed=args.seed)
        write_jsonl(
            config.OUTPUT_DIR
            / f"scores_Bconf_{tag}_{args.retriever}_{args.backend}_seed{args.seed}.jsonl",
            rows,
        )

    if "support" in arms:
        # The label behind the primary metric, not a gate feature: it reads
        # B2's own answer for this seed. Run it in the same process as b2 and
        # the model is loaded once for both.

        from src.support_judge import run_support

        b2_rows = b2_rows if b2_rows is not None else _read_b2(b2_path)
        rows = run_support(run, b2_rows, generator)
        write_jsonl(
            config.OUTPUT_DIR
            / f"support_{tag}_{args.retriever}_{args.backend}_seed{args.seed}.jsonl",
            rows,
        )

    if generator is not None:
        vram = generator.peak_vram_mb()
        if vram:
            print(f"peak VRAM {vram:.0f} MiB")

    print(f"outputs in {config.OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
