"""GeneralQPP: the trained cross-domain gate, as a real baseline (not a citation).

`src/qpp_compare.py` only ever cited the published AUROC (0.856, Veselý et al.
2026 TSD) as a reference number. This module runs the actual feature
extractor and a genuinely fitted model on this project's own data.

The 24-feature extractor (`GeneralQPPExtractor`, vendored verbatim from
`rag-confidence-release/rag_confidence/core/general_qpp_extractor.py`) is
built around cosine-similarity-shaped scores: several features threshold at
0.5/0.7/0.8, which assumes roughly a [0,1] range. BM25's unbounded
term-frequency scores do not live on that scale, so this gate only runs
against the **visual configuration's** cached late-interaction similarity
matrices (ColPali, Nemotron) -- the same shape of score the model was
trained on, unlike BM25.

The model is a fresh fit, not the TSD paper's shipped "production"
checkpoint: training data for that checkpoint included computer_science
itself (under a different retriever), so it would not be a clean transfer
test. `scripts/train_general_qpp.py` instead fits on the other six English
ViDoRe V3 domains (physics, energy, finance_en, hr, industrial,
pharmaceuticals -- finance_fr is excluded, non-English) and never sees
computer_science text, labels, or embeddings during training: a genuine
cross-domain *and* cross-retriever transfer test (train embeddings are
Qwen3-VL-Embedding-8B from the TSD release; test embeddings are our own
cached ColPali/Nemotron runs). This is not the paper's own headline number
(that one is an in-domain, stratified 80/20-per-domain weighted mean) --
it is a new, harder, and more honest number for *this* project.

The fitted (scaler, model) pair lives in `data/general_qpp/model.pkl`. The
six-domain training data is a private external bundle
(`rag-confidence-release`, not public, not redistributable here), so unlike
every other script in this repo, `scripts/train_general_qpp.py` is not
reproducible by a stranger -- only its output (this pickle, plus
`data/general_qpp/provenance.json` recording the held-out AUROC and the
exact training domains/seed) is committed.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
from scipy.stats import skew

import config


@dataclass
class GeneralQPPFeatures:
    top1_minus_p99: float
    top1_vs_top10_gap: float
    sim_std_top10: float
    sim_slope: float
    bimodal_gap: float
    exp_decay_rate: float
    percentile_99: float
    n_above_08: int
    n_above_07: int
    skewness_top50: float
    top5_concentration: float
    max_second_deriv: float
    n_above_tau: int
    top1_margin_over_tau: float
    gap_concentration: float
    query_char_len: int
    query_word_count: int
    has_numbers: int
    n_punctuation: int
    avg_word_length: float
    sim_mean_all: float
    sim_median_all: float
    sim_max: float
    sim_percentile_range: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_vector(self) -> np.ndarray:
        return np.array(
            [getattr(self, name) for name in GeneralQPPExtractor.FEATURE_NAMES],
            dtype=np.float32,
        )


class GeneralQPPExtractor:
    """Port of rag_confidence.core.general_qpp_extractor.

    See src/general_qpp.py's module docstring for provenance and the
    BM25-incompatibility caveat. `score_mode="cosine"` (the default) is the
    verbatim original and what the shipped model.pkl was fitted with;
    `score_mode="maxsim"` is the upstream MaxSim-safe variant, needed for
    the ColPali/Nemotron caches (see `_count_above`).
    """

    FEATURE_NAMES = [
        "top1_minus_p99",
        "top1_vs_top10_gap",
        "sim_std_top10",
        "sim_slope",
        "bimodal_gap",
        "exp_decay_rate",
        "percentile_99",
        "n_above_08",
        "n_above_07",
        "skewness_top50",
        "top5_concentration",
        "max_second_deriv",
        "n_above_tau",
        "top1_margin_over_tau",
        "gap_concentration",
        "query_char_len",
        "query_word_count",
        "has_numbers",
        "n_punctuation",
        "avg_word_length",
        "sim_mean_all",
        "sim_median_all",
        "sim_max",
        "sim_percentile_range",
    ]

    PUNCTUATION = set(".,;:!?()[]{}\"'-/\\@#$%^&*+=<>|~`")

    def __init__(self, tau: float = 0.5, k: int = 10, score_mode: str = "cosine"):
        # tau=0.5 is the paper's domain-neutral default; the SUJB-calibrated
        # 0.711 would leak domain-specific information into a cross-domain
        # evaluation like this one.
        self.tau = tau
        self.k = k
        if score_mode not in ("cosine", "maxsim"):
            raise ValueError(f"score_mode must be 'cosine' or 'maxsim', got {score_mode!r}")
        self.score_mode = score_mode

    def _count_above(self, sims: np.ndarray, threshold: float) -> int:
        """Count scores above a threshold, interpreted per `score_mode`.

        Ported from the upstream extractor (rag-confidence, 2026-09 MaxSim
        spike). In "cosine" mode the threshold is absolute, the original
        behaviour. In "maxsim" mode late-interaction scores sit in a narrow
        high band where absolute cosine thresholds never bite, so
        n_above_08, n_above_07 and n_above_tau are constant and dividing by
        the token count does not change that. The threshold t in (0, 1) is
        then read relative to the distribution's own shape: scores above
        median + t * (max - median), i.e. pages in the top (1 - t) fraction
        of the range between the median page and the best page. Shift- and
        scale-invariant, and unlike a quantile count it varies with how heavy
        the upper tail is.
        """
        if self.score_mode == "cosine":
            return int((sims >= threshold).sum())
        med, top = float(np.median(sims)), float(np.max(sims))
        cut = med + threshold * (top - med)
        return int((sims > cut).sum())

    def extract(self, query: str, similarities: np.ndarray) -> GeneralQPPFeatures:
        return GeneralQPPFeatures(
            **self._extract_distribution_features(similarities),
            **self._extract_query_features(query),
            **self._extract_global_features(similarities),
        )

    def _extract_distribution_features(self, similarities: np.ndarray) -> Dict[str, Any]:
        sorted_sims = np.sort(similarities)[::-1]
        n = len(sorted_sims)

        p99 = np.percentile(sorted_sims, 99)
        top10 = sorted_sims[: min(10, n)]
        top50 = sorted_sims[: min(50, n)]
        top100 = sorted_sims[: min(100, n)]

        top1_minus_p99 = sorted_sims[0] - p99
        top1_vs_top10_gap = sorted_sims[0] - sorted_sims[min(9, n - 1)]
        sim_std_top10 = float(np.std(top10))

        if len(top10) >= 2:
            sim_slope = float(np.polyfit(np.arange(len(top10)), top10, 1)[0])
        else:
            sim_slope = 0.0

        top3_mean = np.mean(sorted_sims[: min(3, n)])
        if n >= 30:
            rest_mean = np.mean(sorted_sims[10:30])
        elif n > 10:
            rest_mean = np.mean(sorted_sims[10:])
        else:
            rest_mean = np.mean(sorted_sims)
        bimodal_gap = top3_mean - rest_mean

        if len(top10) >= 2:
            log_scores = np.log(np.maximum(top10, 1e-8))
            exp_decay_rate = float(np.polyfit(np.arange(len(top10)), log_scores, 1)[0])
        else:
            exp_decay_rate = 0.0

        n_above_08 = self._count_above(sorted_sims, 0.8)
        n_above_07 = self._count_above(sorted_sims, 0.7)

        top5_sum = sorted_sims[: min(5, n)].sum()
        top100_sum = top100.sum() + 1e-8
        top5_concentration = top5_sum / top100_sum

        if len(top50) >= 3:
            skewness_top50 = float(skew(top50))
        else:
            skewness_top50 = 0.0

        if n >= 32:
            second_deriv = np.diff(sorted_sims[:30], n=2)
            max_second_deriv = float(np.max(second_deriv))
        else:
            max_second_deriv = 0.0

        n_above_tau = self._count_above(sorted_sims, self.tau)
        top1_margin_over_tau = max(0.0, sorted_sims[0] - self.tau)

        gap_1_2 = sorted_sims[0] - sorted_sims[1] if n >= 2 else 0.0
        total_gap = sorted_sims[0] - sorted_sims[min(9, n - 1)] if n >= 2 else 1e-8
        gap_concentration = gap_1_2 / (total_gap + 1e-8)

        return {
            "top1_minus_p99": top1_minus_p99,
            "top1_vs_top10_gap": top1_vs_top10_gap,
            "sim_std_top10": sim_std_top10,
            "sim_slope": sim_slope,
            "bimodal_gap": bimodal_gap,
            "exp_decay_rate": exp_decay_rate,
            "percentile_99": p99,
            "n_above_08": n_above_08,
            "n_above_07": n_above_07,
            "skewness_top50": skewness_top50,
            "top5_concentration": top5_concentration,
            "max_second_deriv": max_second_deriv,
            "n_above_tau": n_above_tau,
            "top1_margin_over_tau": top1_margin_over_tau,
            "gap_concentration": gap_concentration,
        }

    def _extract_query_features(self, query: str) -> Dict[str, Any]:
        words = query.split()
        word_count = len(words)
        return {
            "query_char_len": len(query),
            "query_word_count": word_count,
            "has_numbers": int(any(c.isdigit() for c in query)),
            "n_punctuation": sum(1 for c in query if c in self.PUNCTUATION),
            "avg_word_length": (sum(len(w) for w in words) / word_count) if word_count else 0.0,
        }

    def _extract_global_features(self, similarities: np.ndarray) -> Dict[str, float]:
        p90 = np.percentile(similarities, 90)
        p10 = np.percentile(similarities, 10)
        return {
            "sim_mean_all": float(np.mean(similarities)),
            "sim_median_all": float(np.median(similarities)),
            "sim_max": float(np.max(similarities)),
            "sim_percentile_range": p90 - p10,
        }

    def extract_batch(self, queries: List[str], similarity_matrix: np.ndarray) -> np.ndarray:
        features = np.zeros((len(queries), len(self.FEATURE_NAMES)), dtype=np.float32)
        for i, (query, similarities) in enumerate(zip(queries, similarity_matrix)):
            features[i] = self.extract(query, similarities).to_vector()
        return features


def load_fitted_model(path=None):
    """(scaler, model) as pickled by scripts/train_general_qpp.py.

    Plain pickle.load of a {"scaler", "model", ...} dict -- deliberately not
    importing rag_confidence.core.qpp_model, so this repo depends on nothing
    outside numpy/scipy/scikit-learn.
    """
    import pickle

    path = path or config.GENERAL_QPP_MODEL_PATH
    with open(path, "rb") as handle:
        state = pickle.load(handle)
    return state["scaler"], state["model"]


def predict(scaler, model, features):
    """Probability of Hit@k, for a (n_queries, 24) feature matrix."""
    X = scaler.transform(features) if scaler is not None else features
    return np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)
