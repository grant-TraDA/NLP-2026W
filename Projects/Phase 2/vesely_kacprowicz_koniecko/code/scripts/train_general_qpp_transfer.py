"""Train GeneralQPP on ViDoRe, validate it on the annotated course corpus.

Two training sources, both scored with the MaxSim-safe feature mode
(src/general_qpp.py, score_mode="maxsim"), because the three absolute-threshold
features (n_above_08, n_above_07, n_above_tau) are constant on late-interaction
scores and silently killed the earlier cosine-mode transfer:

* ``cache``  -- the ViDoRe V3 computer_science cache of the SAME retriever that
  is tested (ColPali or Nemotron): 1290 queries in six languages over 1360
  pages, per-token-normalised MaxSim. Same retriever, same score shape, a
  different corpus: the cleanest "ViDoRe -> course" transfer available here.
  An in-domain reference holds out one fifth of the base questions (all six
  translations together) at seed 42.
* ``tsd``    -- the seven English ViDoRe V3 domains of the TSD 2026 release
  (Qwen3-VL-Embedding-8B cosine similarities, private bundle, dune only), the
  data the shipped model.pkl was fitted on, now with MaxSim-safe features. A
  different embedding family from the test caches, so this is the harder,
  cross-embedding transfer; computer_science held out gives its in-domain
  reference.

Training label: a fully relevant (grade 2) page among the top-k, the published
Hit@k target. Course validation: the three targets src/qpp_compare.py reports
(answerable question with an annotated evidence page in the top-k; the same on
answerable questions only; any annotated page retrieved). The training-free G1
rank average is printed on the same rows for scale.

Run (dune, where both caches and the TSD bundle live):
    python scripts/train_general_qpp_transfer.py            # k = 10 and 5
    python scripts/train_general_qpp_transfer.py --k 10 --no-tsd
Writes outputs/general_qpp_transfer.json and data/general_qpp/transfer_*.pkl;
model.pkl, the shipped cosine-mode model, is left untouched.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.cached_run import CACHES, cache_path  # noqa: E402
from src.corpus import VIDORE_QUERY_COLUMNS, _parquet_rows, load_vidore_qrels  # noqa: E402
from src.general_qpp import GeneralQPPExtractor  # noqa: E402
from src.qpp_compare import auroc, average_ranks, course_labels, features_at_k  # noqa: E402
from src.questions import check_alignment, load_gold_items  # noqa: E402

SEED = 42
SUBSET = "computer_science"
TSD_DOMAINS = [
    "computer_science",
    "energy",
    "finance_en",
    "hr",
    "industrial",
    "pharmaceuticals",
    "physics",
]
TSD_HELD_OUT = "computer_science"
G1_NAMES = ("top_score", "relative_gap", "n_above_half_top")


def fit(X, y):
    """The recipe of scripts/train_general_qpp.py, unchanged."""
    scaler = StandardScaler()
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        alpha=0.1,
        max_iter=2000,
        early_stopping=True,
        random_state=SEED,
    )
    model.fit(scaler.fit_transform(X), y)
    return scaler, model


def score(scaler, model, X):
    return model.predict_proba(scaler.transform(X))[:, 1]


def fmt(value):
    return "n/a" if value is None else "%.3f" % value


# ---------------------------------------------------------------------
# training data
# ---------------------------------------------------------------------
def vidore_cache_xy(retriever, extractor, k):
    """Features, Hit@k labels, base-question groups and language for the
    ViDoRe computer_science cache of `retriever`, all 1290 queries."""
    with np.load(cache_path(retriever, SUBSET, "vidore_v3"), allow_pickle=False) as data:
        similarity = data["similarity"].astype(np.float32)
        n_tokens = data["n_tokens"].astype(np.float32)
        query_ids = [str(q) for q in data["query_ids"]]
        base_ids = [str(b) for b in data["base_ids"]]
        corpus_ids = [str(c) for c in data["corpus_ids"]]
    normalized = similarity / n_tokens[:, None]
    rows = _parquet_rows(config.VIDORE_DIR / SUBSET / "queries", VIDORE_QUERY_COLUMNS)
    text_of = {str(r["query_id"]): (r["query"], r["language"]) for r in rows}
    qrels = load_vidore_qrels(SUBSET)
    X, y, groups, languages = [], [], [], []
    for row, query_id in enumerate(query_ids):
        text, language = text_of[query_id]
        gold = qrels.get(query_id, {})
        order = np.argsort(similarity[row])[::-1][:k]
        X.append(extractor.extract(text, normalized[row]).to_vector())
        y.append(any(gold.get(f"{SUBSET}/{corpus_ids[i]}", 0) >= 2 for i in order))
        groups.append(base_ids[row])
        languages.append(language)
    return np.array(X), np.array(y, dtype=int), np.array(groups), np.array(languages)


def tsd_domain_xy(tsd_dir, name, extractor, k):
    """One TSD-release domain: Qwen3-VL-Embedding-8B cosine similarities."""
    with open(tsd_dir / f"vidore_v3_{name}.json", encoding="utf-8") as handle:
        payload = json.load(handle)
    npz = np.load(tsd_dir / f"vidore_v3_{name}.npz")
    similarity, query_ids, corpus_ids = npz["similarity"], npz["query_ids"], npz["corpus_ids"]
    qrels = payload["qrels"]
    X, y = [], []
    for i, text in enumerate(payload["query_texts"]):
        order = np.argsort(similarity[i])[::-1][:k]
        gold = qrels.get(str(int(query_ids[i])), {})
        X.append(extractor.extract(text, similarity[i]).to_vector())
        y.append(any(gold.get(str(int(corpus_ids[j])), 0) >= 2 for j in order))
    return np.array(X), np.array(y, dtype=int)


# ---------------------------------------------------------------------
# the course corpus (validation only, never trained on)
# ---------------------------------------------------------------------
def course_set(retriever, extractor, k):
    """Features, the three label vectors and the G1 reference scores."""
    with np.load(cache_path(retriever, corpus="course_files"), allow_pickle=False) as data:
        similarity = data["similarity"].astype(np.float32)
        n_tokens = data["n_tokens"].astype(np.float32)
        query_ids = [str(q) for q in data["query_ids"]]
        corpus_ids = [str(c) for c in data["corpus_ids"]]
    gold = load_gold_items()
    check_alignment(retriever + " course cache", query_ids, gold)
    normalized = similarity / n_tokens[:, None]
    X, labels, g1_columns = [], {"target_in_topk": [], "any_in_topk": [], "eligible": []}, {n: [] for n in G1_NAMES}
    for row, question in enumerate(gold):
        order = np.argsort(similarity[row])[::-1]
        units = [corpus_ids[i] for i in order[:k]]
        X.append(extractor.extract(question["text"], normalized[row]).to_vector())
        for key, value in course_labels(question, units).items():
            labels[key].append(value)
        for name, value in features_at_k(similarity[row][order], k).items():
            g1_columns[name].append(value)
    labels = {key: np.array(value, dtype=bool) for key, value in labels.items()}
    g1 = sum(average_ranks(g1_columns[n]) for n in G1_NAMES) / len(G1_NAMES)
    return np.array(X), labels, g1


def course_targets(labels):
    """(name, label vector, mask) for the three course targets."""
    return (
        ("answerable + evidence page in top-k", labels["target_in_topk"], None),
        ("same, answerable questions only", labels["target_in_topk"], labels["eligible"]),
        ("any annotated page in top-k", labels["any_in_topk"], None),
    )


def evaluate_on_course(scores, labels):
    out = {}
    for name, y, mask in course_targets(labels):
        yy, ss = (y[mask], scores[mask]) if mask is not None else (y, scores)
        out[name] = {"positives": int(yy.sum()), "n": int(len(yy)), "auroc": auroc(ss, yy)}
    return out


def constant_feature_count(extractor_mode, retriever):
    """How many of the 24 features never vary over the course queries."""
    extractor = GeneralQPPExtractor(tau=config.GENERAL_QPP_TAU, score_mode=extractor_mode)
    X, _, _ = course_set(retriever, extractor, 10)
    return int((X.std(axis=0) == 0).sum())


# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", default=[10, 5], help="Hit@k and top-k for the labels")
    parser.add_argument("--tsd-dir", default=str(Path.home() / "general_qpp_train_data"))
    parser.add_argument("--no-tsd", action="store_true", help="skip the TSD-release source")
    args = parser.parse_args()
    tsd_dir = Path(args.tsd_dir).expanduser()
    use_tsd = not args.no_tsd and tsd_dir.exists()
    if not args.no_tsd and not use_tsd:
        print(f"TSD bundle not found at {tsd_dir}; the tsd source is skipped")

    results = {"seed": SEED, "feature_mode": "maxsim", "constant_features_on_course": {}, "runs": []}
    print("constant features over the 132 course queries (of 24):")
    for retriever in CACHES:
        counts = {mode: constant_feature_count(mode, retriever) for mode in ("cosine", "maxsim")}
        results["constant_features_on_course"][retriever] = counts
        print(f"  {retriever:9s} cosine mode {counts['cosine']}, maxsim mode {counts['maxsim']}")

    out_dir = config.GENERAL_QPP_MODEL_PATH.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in args.k:
        extractor = GeneralQPPExtractor(tau=config.GENERAL_QPP_TAU, k=k, score_mode="maxsim")
        course = {r: course_set(r, extractor, k) for r in CACHES}

        print("\n" + "=" * 72)
        print(f"k = {k}: training label = grade-2 page in top-{k}")
        print("=" * 72)

        # --- source A: the same retriever's ViDoRe cache -----------------
        for retriever in CACHES:
            X, y, groups, languages = vidore_cache_xy(retriever, extractor, k)
            split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
            train_idx, held_idx = next(split.split(X, y, groups))
            scaler, model = fit(X[train_idx], y[train_idx])
            held = score(scaler, model, X[held_idx])
            english = languages[held_idx] == "english"
            in_domain = {
                "held_out_queries": int(len(held_idx)),
                "held_out_base_questions": int(len(set(groups[held_idx]))),
                "auroc_all_languages": auroc(held, y[held_idx].astype(bool)),
                "auroc_english": auroc(held[english], y[held_idx][english].astype(bool)),
            }
            # the transfer model sees every ViDoRe query; the course set is
            # never part of training, so nothing is held out for it
            scaler_all, model_all = fit(X, y)
            Xc, labels, g1 = course[retriever]
            transfer = evaluate_on_course(score(scaler_all, model_all, Xc), labels)
            g1_ref = evaluate_on_course(g1, labels)
            run = {
                "source": f"vidore cache ({retriever})",
                "retriever_tested": retriever,
                "k": k,
                "n_train": int(len(X)),
                "train_positive_rate": float(y.mean()),
                "in_domain": in_domain,
                "course": transfer,
                "course_g1_rank_average": g1_ref,
            }
            results["runs"].append(run)
            path = out_dir / f"transfer_cache_{retriever}_k{k}_maxsim.pkl"
            with open(path, "wb") as handle:
                pickle.dump({"scaler": scaler_all, "model": model_all, "provenance": run}, handle)

            print(f"\n--- train: ViDoRe {SUBSET} {retriever} cache, {len(X)} queries, "
                  f"positive rate {y.mean():.3f} ---")
            print(f"  in-domain, {in_domain['held_out_base_questions']} base questions held out: "
                  f"AUROC {fmt(in_domain['auroc_all_languages'])} (all languages), "
                  f"{fmt(in_domain['auroc_english'])} (English)")
            print(f"  course corpus, {retriever}:")
            for name in transfer:
                t, g = transfer[name], g1_ref[name]
                print(f"    {name:38s} positives {t['positives']:3d}/{t['n']:3d}   "
                      f"GeneralQPP {fmt(t['auroc'])}   G1 rank average {fmt(g['auroc'])}")

        # --- source B: the TSD release, seven domains ---------------------
        if use_tsd:
            parts = {name: tsd_domain_xy(tsd_dir, name, extractor, k) for name in TSD_DOMAINS}
            X_all = np.concatenate([parts[n][0] for n in TSD_DOMAINS])
            y_all = np.concatenate([parts[n][1] for n in TSD_DOMAINS])
            X_rest = np.concatenate([parts[n][0] for n in TSD_DOMAINS if n != TSD_HELD_OUT])
            y_rest = np.concatenate([parts[n][1] for n in TSD_DOMAINS if n != TSD_HELD_OUT])
            scaler, model = fit(X_rest, y_rest)
            held_auroc = auroc(score(scaler, model, parts[TSD_HELD_OUT][0]), parts[TSD_HELD_OUT][1].astype(bool))
            scaler_all, model_all = fit(X_all, y_all)
            run = {
                "source": "tsd release (7 English domains, Qwen3-VL-Embedding-8B cosine)",
                "k": k,
                "n_train": int(len(X_all)),
                "train_positive_rate": float(y_all.mean()),
                "in_domain": {
                    "held_out_domain": TSD_HELD_OUT,
                    "n_train_without_it": int(len(X_rest)),
                    "auroc": held_auroc,
                },
                "course": {},
                "course_g1_rank_average": {},
            }
            print(f"\n--- train: TSD release, {len(X_all)} queries over {len(TSD_DOMAINS)} domains, "
                  f"positive rate {y_all.mean():.3f} ---")
            print(f"  in-domain, {TSD_HELD_OUT} held out: AUROC {fmt(held_auroc)}")
            for retriever in CACHES:
                Xc, labels, g1 = course[retriever]
                transfer = evaluate_on_course(score(scaler_all, model_all, Xc), labels)
                run["course"][retriever] = transfer
                run["course_g1_rank_average"][retriever] = evaluate_on_course(g1, labels)
                print(f"  course corpus, {retriever}:")
                for name in transfer:
                    t = transfer[name]
                    print(f"    {name:38s} positives {t['positives']:3d}/{t['n']:3d}   "
                          f"GeneralQPP {fmt(t['auroc'])}")
            results["runs"].append(run)
            with open(out_dir / f"transfer_tsd_k{k}_maxsim.pkl", "wb") as handle:
                pickle.dump({"scaler": scaler_all, "model": model_all, "provenance": run}, handle)

    out_path = config.OUTPUT_DIR / "general_qpp_transfer.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {out_path.name}")


if __name__ == "__main__":
    main()
