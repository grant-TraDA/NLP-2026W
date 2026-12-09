import argparse
import gc
import logging
import time

import torch

from rag_frameworks_comparison.config import BASELINES, DATASETS, FRAMEWORKS
from rag_frameworks_comparison.evaluate import (
    load_corpus_and_embeds,
    load_docs_and_gt,
    run,
    run_native,
)
from rag_frameworks_comparison.memory_monitoring import (
    MemoryMonitor,
    save_resource_metrics,
)
from rag_frameworks_comparison.retrievers.controlled import (
    BM25Retriever,
    FlashRAGRetriever,
    LangChainRetriever,
    LlamaRetriever,
    NumpyRetriever,
)
from rag_frameworks_comparison.retrievers.native import *

logger = logging.getLogger(__name__)


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["controlled", "native"],
        required=True,
        help="Mode in which you want to run experiments.",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        choices=list(DATASETS.keys()),
        required=True,
        help="Dataset to run experiment on.",
    )
    parser.add_argument(
        "-fr",
        "--framework",
        choices=FRAMEWORKS + BASELINES,
        nargs="+",
        help="Framework(s) to run experiment on",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = args.dataset

    if args.mode == "controlled":
        corpus, embeds = load_corpus_and_embeds(dataset)
        chunks = corpus.chunks
        questions = [item["question"] for item in corpus.ground_truth.values()]
        builders = {
            "numpy": lambda: NumpyRetriever(embeds, dataset),
            "llama_index": lambda: LlamaRetriever(embeds, dataset, chunks),
            "langchain": lambda: LangChainRetriever(embeds, dataset, chunks),
            "flashrag": lambda: FlashRAGRetriever(embeds, dataset, chunks),
            "bm25": lambda: BM25Retriever(chunks, questions, dataset),
        }
        selected = args.framework or list(builders.keys())

        for name in selected:
            if name not in builders:
                continue

            init_monitor = MemoryMonitor()
            init_monitor.start()

            try:
                t0 = time.perf_counter()
                retriever = builders[name]()
                init_s = time.perf_counter() - t0
            finally:
                init_monitor.stop()

            logger.info(f"{name} (init time: {init_s:.3f}s)")
            logger.info(f"{name} init memory: {init_monitor.get_results()}")

            retriever.retrieve(0, 5)

            retrieval_monitor = MemoryMonitor()
            retrieval_monitor.start()

            try:
                run(retriever, name, dataset, corpus)
            finally:
                retrieval_monitor.stop()

            logger.info(f"{name} retrieval memory: {retrieval_monitor.get_results()}")

            save_resource_metrics(
                dataset=dataset,
                mode=args.mode,
                name=name,
                init_s=init_s,
                init_monitor=init_monitor,
                retrieval_monitor=retrieval_monitor,
            )

    elif args.mode == "native":
        docs = load_docs_and_gt(dataset)
        builders = {
            "llama_index": lambda: NativeLlamaRetriver(docs.documents, dataset),
            "langchain": lambda: NativeLangChainRetriever(docs.documents, dataset),
            "flashrag": lambda: NativeFlashRAGRetriever(docs.documents, dataset),
        }
        selected = args.framework or list(builders.keys())

        for name in selected:
            if name not in builders:
                continue

            init_monitor = MemoryMonitor()
            init_monitor.start()

            try:
                t0 = time.perf_counter()
                retriever = builders[name]()
                init_s = time.perf_counter() - t0
            finally:
                init_monitor.stop()
            
            logger.info(f"{name} (init time: {init_s:.3f}s)")
            logger.info(f"{name} init memory: {init_monitor.get_results()}")

            retriever.retrieve("warmup query", 5)

            retrieval_monitor = MemoryMonitor()
            retrieval_monitor.start()

            try:
                run_native(retriever, name, dataset, docs)
            finally:
                retrieval_monitor.stop()

            logger.info(f"{name} retrieval memory: {retrieval_monitor.get_results()}")

            save_resource_metrics(
                dataset=dataset,
                mode=args.mode,
                name=name,
                init_s=init_s,
                init_monitor=init_monitor,
                retrieval_monitor=retrieval_monitor,
            )

            del retriever
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
