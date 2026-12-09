"""Build the visual-retriever cache of the course corpus (ColPali or Nemotron ColEmbed).

The visual configuration of the plan retrieves whole slide pages with a
late-interaction vision-language retriever. For ViDoRe the pipeline reads
caches that were built elsewhere (src/cached_run.py). This script builds the
same layout-2 cache for the lecturer's slides, so `main.py --corpus
course_files --retriever colpali|nemotron` works exactly like on ViDoRe.

It does not reimplement the scoring. It drives the Stage 1 builder of the
rag-confidence project (`rag_confidence.scripts.build_interaction_cache`,
the code that produced the ViDoRe caches: same MaxSim accumulation, same
top-slot replacement rule, same provenance fields) through its
`embedder_factory` hook, and supplies the course pages and questions in place
of a ViDoRe domain. Two embedders are provided:

    colpali    vidore/colpali-v1.3 through colpali-engine 0.3.12, using the
               ColPaliEmbedder adapter of sujbot-papers (the adapter the
               ViDoRe ColPali cache was built with).
    nemotron   nvidia/nemotron-colembed-vl-8b-v2 loaded locally with
               transformers (trust_remote_code). The ViDoRe cache was built
               against a served instance of the same model; the local path
               strips the zero rows the model returns for padded positions,
               which is what the server-side norm stripping did.

Inputs:  data/course_files/pages/<doc>#p<N>.png   (render with `--render`)
         data/questions/questions.json             (query id = item id)
Outputs: <out-dir>/course_files_{meta.npz,interaction.npy,query_vectors.npy}
         data/course_files/meta_<model>.npz        (copy of the meta file,
                                                    where src/cached_run.py
                                                    looks for it)
         <out-dir>/manifest_course_files.json

Runs on dune only (GPU, rag-confidence checkout), always under the GPU lock:

    gpu-run -w ~/venv/ml/bin/python scripts/build_visual_cache.py --retriever colpali --smoke
    gpu-run -w ~/venv/ml/bin/python scripts/build_visual_cache.py --retriever colpali
    gpu-run -w ~/venv/ml/bin/python scripts/build_visual_cache.py --retriever nemotron

The course corpus is sensitive: nothing here calls an external service except
the one-time weight download from Hugging Face, which sends no course data.
"""

import argparse
import datetime as dt
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RETRIEVERS = {
    # name -> (model id, meta file src/cached_run.py expects, page buffer width)
    "colpali": ("vidore/colpali-v1.3", "meta_colpali-v1.3.npz", 1040),
    # 1024 as in the ViDoRe run: the processor caps pages at 802816 pixels, 784 image tokens
    "nemotron": ("nvidia/nemotron-colembed-vl-8b-v2", "meta_nemotron-colembed-vl-8b-v2.npz", 1024),
}
DEFAULT_RAG_CONFIDENCE = os.path.expanduser("~/from-sujbot-dev/rag-confidence")
DEFAULT_ADAPTER = os.path.expanduser("~/from-sujbot-dev/sujbot-papers/analysis/colpali_embedder.py")
PAGES_DIR = config.COURSE_FILES_DIR / "pages"
RENDER_ZOOM = 2.0
SCRIPT_VERSION = "1.0.0"
SMOKE_PAGES, SMOKE_QUERIES = 3, 2
PAGE_RE = re.compile(r"^(?P<doc>.+\.pdf)#p(?P<page>\d+)\.png$")


# --- course corpus -----------------------------------------------------------

def render_pages(zoom=RENDER_ZOOM):
    """One PNG per slide under data/course_files/pages, named <doc>#p<N>.png."""
    import fitz

    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    for pdf in sorted(config.COURSE_FILES_DIR.glob("*.pdf")):
        doc = fitz.open(pdf)
        for number, page in enumerate(doc, start=1):
            out = PAGES_DIR / f"{pdf.name}#p{number}.png"
            if out.exists():
                continue
            page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).save(out)
            written += 1
        print(f"{pdf.name}: {doc.page_count} pages")
    print(f"rendered {written} new page images into {PAGES_DIR}")


def course_page_ids():
    """Unit ids of the slides, in the order src.corpus.load_course_files uses:
    documents sorted by name, pages ascending. Ids match that loader."""
    found = []
    for path in PAGES_DIR.glob("*.png"):
        m = PAGE_RE.match(path.name)
        if m:
            found.append((m.group("doc"), int(m.group("page"))))
    if not found:
        raise SystemExit(f"no page images in {PAGES_DIR}; run with --render first")
    found.sort()
    return [f"{doc}#p{page}" for doc, page in found]


def iter_course_pages(page_ids):
    for index, page_id in enumerate(page_ids):
        yield index, (PAGES_DIR / f"{page_id}.png").read_bytes()


def course_queries():
    with open(config.QUESTIONS_FILE, encoding="utf-8") as handle:
        items = json.load(handle)["items"]
    texts = [item["question"] for item in items]
    qids = [str(item["id"]) for item in items]
    return texts, qids, list(qids)  # no translations, so base id = query id


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def course_input_hashes():
    hashes = {pdf.name: sha256_file(pdf) for pdf in sorted(config.COURSE_FILES_DIR.glob("*.pdf"))}
    hashes[config.QUESTIONS_FILE.name] = sha256_file(config.QUESTIONS_FILE)
    hashes["page_render"] = f"pymupdf zoom {RENDER_ZOOM} PNG, named <doc>#p<N>.png"
    return hashes


# --- embedders -----------------------------------------------------------------

def load_colpali_adapter(path):
    """Import sujbot-papers' ColPaliEmbedder from its file, without the package."""
    spec = importlib.util.spec_from_file_location("colpali_embedder", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import the ColPali adapter from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NemotronEmbedder:
    """The builder's embedder contract on top of the model's own remote code.

    `forward_queries` / `forward_images` return (B, L, D) tensors, L2-normalised,
    with padded positions zeroed. The builder's custom-embedder path does not
    strip zero rows, so they are removed here (norm below `pad_eps`), which is
    what the ColEmbed client did for the served ViDoRe run.
    """

    def __init__(self, model_id, device="cuda", dtype="bfloat16", attn="sdpa",
                 image_batch=4, query_batch=16, local_files_only=False, pad_eps=1e-6):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.attn = attn
        self.image_batch = int(image_batch)
        self.query_batch = int(query_batch)
        self.local_files_only = local_files_only
        self.pad_eps = pad_eps
        self._model = None

    def load(self):
        import torch
        from transformers import AutoModel

        self._model = AutoModel.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            torch_dtype=getattr(torch, self.dtype),
            device_map=self.device,
            attn_implementation=self.attn,
            local_files_only=self.local_files_only,
        ).eval()
        self._serialise_dataloaders()
        return self

    def _serialise_dataloaders(self):
        """The remote code builds its document DataLoader with num_workers=8 and
        pin_memory=True. The workers receive the CUDA-resident model by pickling,
        which fails on ROCm (hipErrorInvalidValue in _share_cuda_). Rebinding the
        name the module looks up at call time keeps everything in-process; the
        embeddings are unchanged, only the image preprocessing runs serially."""
        import sys
        import torch.utils.data as tud

        module = sys.modules[type(self._model).__module__]

        class SerialDataLoader(tud.DataLoader):
            def __init__(self, *args, **kwargs):
                kwargs["num_workers"] = 0
                kwargs["pin_memory"] = False
                kwargs.pop("prefetch_factor", None)
                kwargs.pop("persistent_workers", None)
                super().__init__(*args, **kwargs)

        module.DataLoader = SerialDataLoader

    def _strip(self, batch, what):
        import torch

        arr = batch.detach().to(torch.float32).cpu().numpy()
        out = []
        for i, item in enumerate(arr):
            keep = np.linalg.norm(item, axis=-1) > self.pad_eps
            vecs = np.ascontiguousarray(item[keep])
            if vecs.shape[0] == 0:
                raise RuntimeError(f"{what} item {i} of the batch has no non-zero rows")
            if not np.isfinite(vecs).all():
                raise RuntimeError(f"non-finite {what} embedding (item {i}) under dtype {self.dtype}")
            out.append(vecs)
        return out

    def embed_images(self, image_bytes):
        import torch
        from PIL import Image

        out = []
        for start in range(0, len(image_bytes), self.image_batch):
            chunk = image_bytes[start:start + self.image_batch]
            images = [Image.open(io.BytesIO(b)).convert("RGB") for b in chunk]
            with torch.no_grad():
                emb = self._model.forward_images(images, batch_size=len(images))
            out.extend(self._strip(emb, "page"))
        return out

    def embed_queries(self, texts):
        return self.embed_queries_batched(texts, self.query_batch)

    def embed_queries_batched(self, texts, batch_size=None):
        import torch

        size = int(batch_size or self.query_batch)
        out = []
        for start in range(0, len(texts), size):
            with torch.no_grad():
                emb = self._model.forward_queries(list(texts[start:start + size]), batch_size=size)
            out.extend(self._strip(emb, "query"))
        return out

    def describe(self):
        import torch
        import transformers

        return {
            "model_id": self.model_id,
            "loader": "transformers AutoModel, trust_remote_code",
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "dtype": self.dtype,
            "attn_implementation": self.attn,
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "image_batch": self.image_batch,
            "query_batch": self.query_batch,
            "pad_stripping": f"rows with L2 norm <= {self.pad_eps}",
            "dataloader": "in-process (num_workers forced to 0, pin_memory off)",
            "image_pixel_budget": "processor default (size.longest_edge 802816 = 1024 x 28 x 28), same as the served ViDoRe run",
        }

    def close(self):
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


# --- the build -------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retriever", choices=sorted(RETRIEVERS), required=True)
    ap.add_argument("--render", action="store_true", help="render missing page images first")
    ap.add_argument("--out-dir", default=None,
                    help="cache directory (default data/course_files/visual_cache/<retriever>)")
    ap.add_argument("--rag-confidence", default=DEFAULT_RAG_CONFIDENCE,
                    help="checkout of rag-confidence providing the Stage 1 builder")
    ap.add_argument("--colpali-adapter", default=DEFAULT_ADAPTER,
                    help="path of sujbot-papers' analysis/colpali_embedder.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="auto", help="colpali: auto|float16|bfloat16|float32; nemotron: bfloat16|float16")
    ap.add_argument("--attn", default="sdpa", help="nemotron attention implementation (sdpa or eager; no flash-attn on ROCm)")
    ap.add_argument("--image-batch", type=int, default=None)
    ap.add_argument("--query-batch", type=int, default=32)
    ap.add_argument("--n-patches", type=int, default=None, help="page buffer width; default per retriever")
    ap.add_argument("--cache-breadth", type=int, default=20)
    ap.add_argument("--allow-download", action="store_true", help="let transformers fetch missing weights")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_PAGES} pages, {SMOKE_QUERIES} queries, separate out dir")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-memory-guard", action="store_true")
    ap.add_argument("--no-disk-guard", action="store_true")
    args = ap.parse_args(argv)
    model_id, meta_name, n_patches = RETRIEVERS[args.retriever]
    args.model_id, args.meta_name = model_id, meta_name
    args.n_patches = args.n_patches or n_patches
    args.image_batch = args.image_batch or (8 if args.retriever == "colpali" else 4)
    args.out_dir = Path(args.out_dir or config.COURSE_FILES_DIR / "visual_cache" / args.retriever)
    if args.smoke:
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_smoke")
    return args


COLPALI_QUERY_PREFIX = "Query: "


def make_embedder(args):
    if args.retriever == "colpali":
        adapter = load_colpali_adapter(args.colpali_adapter)
        emb = adapter.ColPaliEmbedder(
            model_id=args.model_id, dtype=args.dtype, device=args.device,
            image_batch=args.image_batch, query_batch=args.query_batch,
            local_files_only=not args.allow_download,
        )
        emb.load()
        # The ViDoRe cache was built with colpali-engine 0.3.12, whose processor
        # prepended "Query: " to every question (the checkpoint's training format).
        # 0.3.18, the first release that loads under transformers 5, defaults the
        # prefix to "" and is otherwise unchanged in query/image processing, so
        # the old prefix is restored here to keep the two caches comparable.
        emb._processor.query_prefix = COLPALI_QUERY_PREFIX
        probe = emb._processor.process_queries(["probe question"])
        decoded = emb._processor.tokenizer.decode(probe["input_ids"][0])
        print(f"colpali query format: {decoded!r}")
        emb.describe = _describe_with_prefix(emb.describe, decoded)
        return emb
    else:
        dtype = "bfloat16" if args.dtype == "auto" else args.dtype
        emb = NemotronEmbedder(
            args.model_id, device=args.device, dtype=dtype, attn=args.attn,
            image_batch=args.image_batch, query_batch=args.query_batch,
            local_files_only=not args.allow_download,
        )
    return emb.load()


def _describe_with_prefix(describe, decoded_probe):
    def wrapped():
        info = dict(describe())
        info["query_prefix"] = COLPALI_QUERY_PREFIX
        info["query_format_probe"] = decoded_probe
        return info
    return wrapped


def main(argv=None):
    args = parse_args(argv)
    if args.render:
        render_pages()

    sys.path.insert(0, args.rag_confidence)
    from rag_confidence.scripts import build_interaction_cache as builder
    from rag_confidence.core.interaction_cache import cache_paths, write_cache

    name = "course_files"
    texts, qids, base_ids = course_queries()
    page_ids = course_page_ids()
    input_hashes = course_input_hashes()
    if args.smoke:
        texts, qids, base_ids = texts[:SMOKE_QUERIES], qids[:SMOKE_QUERIES], base_ids[:SMOKE_QUERIES]
        page_ids = page_ids[:SMOKE_PAGES]
    n_pages = len(page_ids)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.force and not args.smoke and builder.cache_is_complete(str(args.out_dir), name, input_hashes):
        print(f"{name}: complete {args.retriever} cache with matching input hashes already in {args.out_dir}; skipping")
        return 0

    prov = builder.base_provenance(args.model_id, f"local:{args.retriever}", input_hashes)
    prov.update({
        "corpus": name,
        "smoke": bool(args.smoke),
        "driver": f"scripts/build_visual_cache.py {SCRIPT_VERSION}",
        "page_order": "doc_name ascending, page ascending (= src.corpus.load_course_files)",
        "query_order": "data/questions/questions.json item order; base_id = query_id",
        "image_transform": f"PyMuPDF render zoom {RENDER_ZOOM}, PNG bytes decoded with PIL to RGB",
        "hostname": socket.gethostname(),
    })

    print(f"{name}: {len(texts)} queries, {n_pages} pages -> {args.out_dir}  [{args.retriever}: {args.model_id}]")
    t0 = time.perf_counter()
    embedder = make_embedder(args)
    described = embedder.describe()
    prov["embedder"] = described
    try:
        arrays = builder.build_domain(
            embedder, texts, qids, base_ids, iter_course_pages(page_ids), n_pages, page_ids,
            cache_breadth=args.cache_breadth, block_size=args.image_batch,
            n_patches=args.n_patches, query_batch_size=args.query_batch,
            prefetch=True, log=print,
            disk_guard=None if args.no_disk_guard else (lambda nb: builder.check_disk(str(args.out_dir), nb)),
            memory_guard=None if args.no_memory_guard else (lambda nb: builder.check_memory(nb, builder.cgroup_memory_limit())),
            provenance=prov,
        )
    finally:
        embedder.close()
    paths = write_cache(str(args.out_dir), name, arrays)
    wall = time.perf_counter() - t0

    # Where the pipeline looks for it. The smoke build stays in its own folder.
    target = None
    if not args.smoke:
        target = config.COURSE_FILES_DIR / args.meta_name
        shutil.copyfile(paths["meta"], target)

    with np.load(paths["meta"], allow_pickle=False) as meta:
        n_tok = meta["n_tokens"]
        patches = meta["page_n_patches"]
        summary = {
            "n_queries": int(len(meta["query_ids"])),
            "n_pages": int(len(meta["page_ids"])),
            "query_tokens": {"min": int(n_tok.min()), "median": float(np.median(n_tok)), "max": int(n_tok.max())},
            "page_vectors": {"min": int(patches.min()), "max": int(patches.max())},
            "n_shared_prefix_tokens": int(meta["n_shared_prefix_tokens"]),
            "top1_score": {"min": float(meta["page_scores"][:, 0].min()), "max": float(meta["page_scores"][:, 0].max())},
        }
    manifest = {
        "script_version": SCRIPT_VERSION,
        "builder_script_version": builder.SCRIPT_VERSION,
        "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "retriever": args.retriever,
        "model": args.model_id,
        "embedder": described,
        "input_hashes": input_hashes,
        "n_patches_buffer": args.n_patches,
        "cache_breadth": args.cache_breadth,
        "smoke": bool(args.smoke),
        "wall_seconds": round(wall, 1),
        "files": {k: sha256_file(p) for k, p in paths.items()},
        "pipeline_meta_copy": str(target) if target else None,
        "cache": summary,
    }
    manifest_path = args.out_dir / f"manifest_{name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"wrote {paths['meta']}" + (f" and {target}" if target else "") + f" in {wall:.0f} s; manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
