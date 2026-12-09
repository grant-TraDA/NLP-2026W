"""Fit GeneralQPP cross-domain, computer_science held out entirely.

Unlike every other script in this repo, this one is **not** reproducible by
a stranger: the six training domains come from a private external bundle
(`rag-confidence-release`, the TSD 2026 reproducibility artefact), which is
not public and not redistributed here. What IS committed is this script's
output: the fitted (scaler, model) pair at `data/general_qpp/model.pkl` and
`data/general_qpp/provenance.json`, which records the training domains, the
seed, and a held-out sanity-check AUROC -- so the number this project
reports is independently auditable even without the training bundle.

Training uses every language in each of the six domains (GeneralQPP's query
features are designed to be language-agnostic; restricting to English would
only shrink the training set for no benefit). The held-out sanity check
below, by contrast, is NOT this project's reported number -- it scores the
fitted model on computer_science under the TSD release's own embedding
(Qwen3-VL-Embedding-8B), which this project does not otherwise use. The
project-facing number is computed separately, in src/qpp_compare.py, by
scoring this same fitted model on our own cached ColPali/Nemotron runs.

Run (needs ~/general_qpp_train_data/, see src/general_qpp.py docstring):
    python scripts/train_general_qpp.py
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.general_qpp import GeneralQPPExtractor  # noqa: E402
from src.qpp_compare import auroc  # noqa: E402

TRAIN_DOMAINS = ["physics", "energy", "finance_en", "hr", "industrial", "pharmaceuticals"]
HELD_OUT_DOMAIN = "computer_science"
DATA_DIR = Path.home() / "general_qpp_train_data"
HIT_K = 10  # matches the Hit@10 target src/qpp_compare.py already cites
SEED = 42


def load_domain(name):
    with open(DATA_DIR / f"vidore_v3_{name}.json", encoding="utf-8") as handle:
        payload = json.load(handle)
    npz = np.load(DATA_DIR / f"vidore_v3_{name}.npz")
    query_texts = payload["query_texts"]
    qrels = payload["qrels"]
    similarity = npz["similarity"]
    query_ids = npz["query_ids"]
    corpus_ids = npz["corpus_ids"]
    assert len(query_texts) == similarity.shape[0] == len(query_ids), name
    return query_texts, qrels, similarity, query_ids, corpus_ids


def hit_at_k(qrels, query_id, corpus_ids, row_scores, k):
    order = np.argsort(row_scores)[::-1][:k]
    gold = qrels.get(str(int(query_id)), {})
    return any(gold.get(str(int(corpus_ids[i])), 0) >= 2 for i in order)


def build_xy(domains, extractor):
    X, y = [], []
    for name in domains:
        query_texts, qrels, similarity, query_ids, corpus_ids = load_domain(name)
        for i, text in enumerate(query_texts):
            X.append(extractor.extract(text, similarity[i]).to_vector())
            y.append(hit_at_k(qrels, query_ids[i], corpus_ids, similarity[i], HIT_K))
        print(f"  {name}: {len(query_texts)} queries")
    return np.array(X), np.array(y, dtype=int)


def main():
    extractor = GeneralQPPExtractor(tau=config.GENERAL_QPP_TAU)

    print(f"training domains: {TRAIN_DOMAINS}")
    X_train, y_train = build_xy(TRAIN_DOMAINS, extractor)
    print(f"total train: {X_train.shape}, positive rate {y_train.mean():.3f}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        alpha=0.1,
        max_iter=2000,
        early_stopping=True,
        random_state=SEED,
    )
    model.fit(X_scaled, y_train)

    train_auroc = auroc(model.predict_proba(X_scaled)[:, 1], y_train.astype(bool))
    print(f"train AUROC (in-sample): {train_auroc:.4f}")

    print(f"\nheld-out sanity check: {HELD_OUT_DOMAIN}, never seen during training")
    X_held, y_held = build_xy([HELD_OUT_DOMAIN], extractor)
    held_auroc = auroc(model.predict_proba(scaler.transform(X_held))[:, 1], y_held.astype(bool))
    print(
        f"held-out AUROC on {HELD_OUT_DOMAIN} (TSD release's own embedding, "
        f"Hit@{HIT_K}): {held_auroc:.4f}"
    )

    out_dir = config.GENERAL_QPP_MODEL_PATH.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(config.GENERAL_QPP_MODEL_PATH, "wb") as handle:
        pickle.dump({"scaler": scaler, "model": model}, handle)

    provenance = {
        "train_domains": TRAIN_DOMAINS,
        "held_out_domain": HELD_OUT_DOMAIN,
        "hit_k": HIT_K,
        "tau": config.GENERAL_QPP_TAU,
        "seed": SEED,
        "n_train": int(X_train.shape[0]),
        "train_positive_rate": float(y_train.mean()),
        "train_auroc_in_sample": train_auroc,
        "held_out_auroc_tsd_release_embeddings": held_auroc,
        "model_type": "MLPClassifier(128,64,alpha=0.1)",
        "note": (
            "held_out_auroc_tsd_release_embeddings is a sanity check only: "
            "computer_science under the TSD release's own Qwen3-VL-Embedding-8B "
            "similarity matrix, which this project does not otherwise use. "
            "The number this project actually reports scores this same fitted "
            "model on our own cached ColPali/Nemotron runs -- see "
            "src/qpp_compare.py."
        ),
    }
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2)
    print(f"\nwrote {config.GENERAL_QPP_MODEL_PATH.name} and provenance.json to {out_dir}")


if __name__ == "__main__":
    main()
