"""Approximate and exact overlap checks between posts using character 5-gram Jaccard."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

NGRAM = 5
URL_RE = re.compile(r"(?:https?://|www\.|pic\.twitter\.com/)\S+", re.IGNORECASE)
FIELDS = ("teaser", "title", "body")
PAIR_COLUMNS = ["id_a", "id_b", "j_teaser", "j_title", "j_body", "body_chars_min", "exact_teaser", "exact_title", "exact_body"]
_MULT = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD], dtype=np.uint64)


def strip_urls(text: str) -> str:
    return " ".join(URL_RE.sub(" ", text).split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def policy_digest(policy: dict) -> str:
    body = {k: v for k, v in policy.items() if k != "policy_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def shingles(text: str) -> np.ndarray:
    """Sorted unique 32-bit hashes of the character 5-grams of a string."""
    if not text:
        return np.empty(0, dtype=np.uint32)
    if len(text) < NGRAM:
        text = text + " " * (NGRAM - len(text))
    codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    n = len(codes) - NGRAM + 1
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(NGRAM):
            h += codes[k : k + n] * _MULT[k]
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
    return np.unique((h >> np.uint64(32)).astype(np.uint32))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    inter = len(np.intersect1d(a, b, assume_unique=True))
    return inter / (len(a) + len(b) - inter)


def candidate_pairs(sets: list[np.ndarray], rows: np.ndarray, sample: int, df_cap: int, min_shared: int) -> set[tuple[int, int]]:
    """Index pairs (i<j) sharing enough rare sampled 5-grams, with at least one end in rows."""
    kept = [s[s % sample == 0] if sample > 1 else s for s in sets]
    values = np.concatenate(kept)
    docs = np.repeat(np.arange(len(sets)), [len(s) for s in kept])
    if len(values) == 0:
        return set()
    uniq, col = np.unique(values, return_inverse=True)
    df = np.bincount(col, minlength=len(uniq))
    mask = ((df >= 2) & (df <= df_cap))[col]
    mat = csr_matrix((np.ones(mask.sum(), dtype=np.int32), (docs[mask], col[mask])), shape=(len(sets), len(uniq)))
    matt = mat.T.tocsc()
    is_row = np.zeros(len(sets), dtype=bool)
    is_row[rows] = True
    pairs: set[tuple[int, int]] = set()
    for start in range(0, len(rows), 500):
        chunk = rows[start : start + 500]
        prod = (mat[chunk] @ matt).tocoo()
        sel = prod.data >= min_shared
        for r, c in zip(chunk[prod.row[sel]], prod.col[sel], strict=True):
            if r != c and not (is_row[c] and c < r):
                pairs.add((int(min(r, c)), int(max(r, c))))
    return pairs


def exact_pairs(df: pd.DataFrame, column: str, min_chars: int) -> set[tuple[int, int]]:
    """Index pairs sharing an identical value of at least min_chars characters."""
    out: set[tuple[int, int]] = set()
    values = df[column]
    for _, grp in df[values.str.len() >= min_chars].groupby(column, sort=False):
        idx = sorted(grp.index)
        out |= {(a, b) for k, a in enumerate(idx) for b in idx[k + 1 :]}
    return out


def screen_pairs(df: pd.DataFrame, rows: np.ndarray, policy: dict) -> pd.DataFrame:
    """Scored pairs (one end in rows) that are exact matches or reach a record floor."""
    df = df.reset_index(drop=True)
    cols = {"teaser": "teaser_norm", "title": "title_norm", "body": "body_norm"}
    sets = {f: [shingles(t) for t in df[cols[f]]] for f in FIELDS}
    cand: set[tuple[int, int]] = set()
    for f in FIELDS:
        p = policy["retrieval"][f]
        cand |= candidate_pairs(sets[f], rows, p["sample"], p["df_cap"], p["min_shared"])
    min_body = policy["thresholds"]["min_body_chars"]
    is_row = np.zeros(len(df), dtype=bool)
    is_row[rows] = True
    exact = {
        "exact_teaser": exact_pairs(df, "teaser_norm", 1),
        "exact_title": exact_pairs(df, "title_norm", 1),
        "exact_body": exact_pairs(df, "body_norm", min_body),
    }
    for pairs in exact.values():
        cand |= {(i, j) for i, j in pairs if is_row[i] or is_row[j]}
    floors = policy["record_floor"]
    ids = df["post_id"].to_numpy()
    body_len = df["body_norm"].str.len().to_numpy()
    records = []
    for i, j in sorted(cand):
        rec = {"id_a": ids[i], "id_b": ids[j]}
        for f in FIELDS:
            rec[f"j_{f}"] = jaccard(sets[f][i], sets[f][j])
        rec["body_chars_min"] = int(min(body_len[i], body_len[j]))
        for name, pairs in exact.items():
            rec[name] = (i, j) in pairs
        if any(rec[f"j_{f}"] >= floors[f] for f in FIELDS) or any(rec[n] for n in exact):
            records.append(rec)
    return pd.DataFrame(records, columns=PAIR_COLUMNS)


def classify(row: pd.Series, policy: dict) -> str:
    """confirmed, uncertain or none; near teaser or title matches need body corroboration."""
    t = policy["thresholds"]
    if row["exact_teaser"] or row["exact_title"] or row["exact_body"]:
        return "confirmed"
    body_ok = row["body_chars_min"] >= t["min_body_chars"]
    j_body = row["j_body"] if body_ok else 0.0
    if j_body >= t["body_confirm"]:
        return "confirmed"
    near = row["j_teaser"] >= t["teaser_near"] or row["j_title"] >= t["title_near"]
    if near and j_body >= t["body_corroborate"]:
        return "confirmed"
    if near or j_body >= t["body_uncertain"]:
        return "uncertain"
    return "none"
