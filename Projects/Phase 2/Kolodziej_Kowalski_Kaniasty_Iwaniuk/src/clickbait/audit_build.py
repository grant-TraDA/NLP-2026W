"""Build the v5 audited data, overlap audit, manifests and Webis-16 comparison."""

from __future__ import annotations

import hashlib
import html
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from clickbait.audit_clean import clean_with_ledger
from clickbait.dataset import build_raw_frame, normalize_teaser
from clickbait.overlap import classify, policy_digest, screen_pairs, strip_urls
from clickbait.splits import (
    add_group_ids,
    grouped_random_manifest_v5,
    temporal_manifest,
    write_manifest,
)

DEV_MONTHS = ["2016-12", "2017-01"]
MONTHS = ["2016-12", "2017-01", "2017-02", "2017-03", "2017-04"]
WINDOWS = {
    "temporal_w1_dec_jan_feb": (["2016-12"], ["2017-01"], ["2017-02"]),
    "temporal_w2_decjan_feb_mar": (["2016-12", "2017-01"], ["2017-02"], ["2017-03"]),
    "temporal_main": (["2016-12", "2017-01", "2017-02"], ["2017-03"], ["2017-04"]),
}
RANDOM_SEEDS = [42, 43, 44]
MIN_TEST_ROWS = 1000

PROPOSED_POLICY = {
    "version": "v5",
    "frozen_on": "Dec 2016 and Jan 2017 development data",
    "ngram": "character 5-gram Jaccard on whitespace-normalized lowercase text",
    "thresholds": {
        "min_body_chars": 1000,
        "body_confirm": 0.80,
        "body_corroborate": 0.40,
        "body_uncertain": 0.50,
        "teaser_near": 0.40,
        "title_near": 0.50,
    },
    "retrieval": {
        "teaser": {"sample": 1, "df_cap": 100, "min_shared": 3},
        "title": {"sample": 1, "df_cap": 100, "min_shared": 3},
        "body": {"sample": 8, "df_cap": 100, "min_shared": 5},
    },
    "record_floor": {"teaser": 0.3, "title": 0.3, "body": 0.4},
    "rules": [
        "Exact normalized teaser, exact normalized title, or exact body of at least min_body_chars is confirmed.",
        "Body Jaccard of at least body_confirm, with both bodies of at least min_body_chars, is confirmed.",
        "Near teaser or title (teaser_near, title_near) with body Jaccard of at least body_corroborate is confirmed.",
        "Near teaser or title without body corroboration, or body Jaccard of at least body_uncertain alone, is uncertain.",
        "Uncertain pairs are logged and not excluded. Articles about the same event never count without shared text.",
        "Confirmed links form groups. Members in months after the group's earliest month are excluded from the audited pool.",
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def pair_table(df: pd.DataFrame, rows: np.ndarray, policy: dict) -> pd.DataFrame:
    pairs = screen_pairs(df, rows, policy)
    pairs["decision"] = [classify(r, policy) for _, r in pairs.iterrows()]
    return pairs[pairs["decision"] != "none"].reset_index(drop=True)


def review_frame(pairs: pd.DataFrame) -> pd.DataFrame:
    out = pairs[["id_a", "id_b", "j_teaser", "j_title", "j_body", "body_chars_min", "exact_teaser", "exact_title", "exact_body", "decision"]].copy()
    out[["j_teaser", "j_title", "j_body"]] = out[["j_teaser", "j_title", "j_body"]].round(4)
    out[["id_a", "id_b"]] = np.sort(out[["id_a", "id_b"]].to_numpy(), axis=1)
    return out.sort_values(["id_a", "id_b"]).reset_index(drop=True)


def dev_stage(cleaned: pd.DataFrame, policy: dict, out_dir: Path) -> tuple[pd.DataFrame, str]:
    """Screen December and January only and write the review log."""
    dev = cleaned[cleaned["year_month"].isin(DEV_MONTHS)].reset_index(drop=True)
    pairs = pair_table(dev, np.arange(len(dev)), policy)
    log = review_frame(pairs)
    path = out_dir / "dev_review.csv"
    log.to_csv(path, index=False)
    return pairs, sha256_file(path)


def freeze_policy(cleaned: pd.DataFrame, policy_path: Path, out_dir: Path) -> dict:
    pairs, review_sha = dev_stage(cleaned, PROPOSED_POLICY, out_dir)
    policy = dict(PROPOSED_POLICY)
    policy["dev_rows"] = int(cleaned["year_month"].isin(DEV_MONTHS).sum())
    policy["dev_pairs"] = {k: int(v) for k, v in pairs["decision"].value_counts().sort_index().items()}
    policy["dev_review_sha256"] = review_sha
    policy["policy_sha256"] = policy_digest(policy)
    write_json(policy_path, policy)
    return policy


def load_policy(path: Path) -> dict:
    policy = json.loads(path.read_text(encoding="utf-8"))
    if policy_digest(policy) != policy["policy_sha256"]:
        raise ValueError("Frozen policy file does not match its recorded hash")
    return policy


class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def assign_groups(cleaned: pd.DataFrame, confirmed: pd.DataFrame) -> pd.DataFrame:
    """Merge title groups and confirmed links; flag later-month members of each group."""
    cleaned = cleaned.sort_values(["post_timestamp", "post_id"], kind="mergesort").reset_index(drop=True)
    uf = UnionFind(cleaned["post_id"])
    for a, b in zip(confirmed["id_a"], confirmed["id_b"], strict=True):
        uf.union(a, b)
    for _, ids in cleaned.groupby("article_group_key", sort=False)["post_id"]:
        ids = list(ids)
        for other in ids[1:]:
            uf.union(ids[0], other)
    root = cleaned["post_id"].map(uf.find)
    key = cleaned["article_group_key"].groupby(root).transform("min")
    cleaned["group_id"] = "g" + key.map(lambda k: hashlib.sha256(k.encode("utf-8")).hexdigest()[:16])
    first = cleaned.groupby("group_id")["year_month"].transform("min")
    rep = cleaned.groupby("group_id")["post_id"].transform("first")
    cleaned["boundary_excluded"] = cleaned["year_month"] > first
    cleaned["group_representative"] = rep
    return cleaned


def boundary_counts(pairs: pd.DataFrame, cleaned: pd.DataFrame, policy: dict, excluded: set[str]) -> dict:
    """Overlap counts for every partition boundary of every window."""
    month = cleaned.set_index("post_id")["year_month"]
    t = policy["thresholds"]
    pa, pb = pairs["id_a"].map(month), pairs["id_b"].map(month)
    result = {}
    for name, (train, val, test) in WINDOWS.items():
        parts = {"train": train, "val": val, "test": test}
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            cross = (pa.isin(parts[left]) & pb.isin(parts[right])) | (pb.isin(parts[left]) & pa.isin(parts[right]))
            sub = pairs[cross]
            later = np.where(
                sub["id_a"].map(month).isin(parts[right]), sub["id_a"], sub["id_b"]
            )
            conf = sub["decision"] == "confirmed"
            kept = ~(sub["id_a"].isin(excluded) | sub["id_b"].isin(excluded))
            left_ids = set(cleaned.loc[cleaned["year_month"].isin(parts[left]), "post_id"])
            right_ids = set(cleaned.loc[cleaned["year_month"].isin(parts[right]), "post_id"])
            result[f"{name}/{left}-{right}"] = {
                "ids": len(left_ids & right_ids),
                "exact_teaser": int(sub["exact_teaser"].sum()),
                "exact_title": int(sub["exact_title"].sum()),
                "exact_body": int(sub["exact_body"].sum()),
                "near_teaser_jaccard": int((sub["j_teaser"] >= t["teaser_near"]).sum()),
                "near_title_jaccard": int((sub["j_title"] >= t["title_near"]).sum()),
                "near_body_jaccard": int((sub["j_body"] >= t["body_uncertain"]).sum()),
                "confirmed_pairs": int(conf.sum()),
                "uncertain_pairs": int((sub["decision"] == "uncertain").sum()),
                "later_rows_with_confirmed_link": len(set(later[conf.to_numpy()])),
                "confirmed_pairs_remaining_after_exclusion": int((conf & kept).sum()),
            }
    return result


def month_table(df: pd.DataFrame) -> dict:
    g = df.groupby("year_month")["label"].agg(["size", "sum"])
    return {m: {"n": int(r["size"]), "positive": int(r["sum"]), "positive_rate": round(float(r["sum"] / r["size"]), 6)} for m, r in g.iterrows()}


def read_webis16(zip_path: Path) -> pd.DataFrame:
    root = "webis-clickbait-16/"
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        truth = dict(
            line.split(",")
            for line in z.read(root + "truth/majority.csv").decode("utf-8").splitlines()
            if line
        )
        for tid in sorted(truth):
            meta = json.loads(z.read(f"{root}problems/{tid}/{tid}.json").decode("utf-8"))
            page = ""
            html_name = f"{root}problems/{tid}/{tid}.html"
            if html_name in names:
                page = z.read(html_name).decode("utf-8", errors="ignore")
            title = re.search(r"(?is)<title[^>]*>(.*?)</title>", page)
            text = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", page)
            text = re.sub(r"(?s)<!--.*?-->", " ", text)
            text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text))
            rows.append(
                {
                    "post_id": tid,
                    "post_text": meta["text"],
                    "created_at": meta["created_at"],
                    "label": int(truth[tid] == "clickbait"),
                    "target_title": html.unescape(title.group(1)).strip() if title else "",
                    "body": text,
                }
            )
    return pd.DataFrame(rows)


def webis16_stage(root: Path, cleaned: pd.DataFrame, policy: dict, zip_path: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    w16 = read_webis16(zip_path)
    w16["teaser_plain"] = w16["post_text"].map(normalize_teaser)
    w16["teaser_norm"] = w16["post_text"].map(lambda t: normalize_teaser(strip_urls(t)))
    w16["title_norm"] = w16["target_title"].map(normalize_teaser)
    w16["body_norm"] = w16["body"].map(normalize_teaser)
    pool = cleaned[["post_id", "post_text", "title_norm", "body_norm"]].copy()
    pool["teaser_plain"] = pool["post_text"].map(normalize_teaser)
    pool["teaser_norm"] = pool["post_text"].map(lambda t: normalize_teaser(strip_urls(t)))
    pool["source"] = "w17"
    w16["source"] = "w16"
    cols = ["post_id", "teaser_plain", "teaser_norm", "title_norm", "body_norm", "source"]
    both = pd.concat([pool[cols], w16[cols]], ignore_index=True)
    both["post_id"] = both["source"] + ":" + both["post_id"]
    rows = np.flatnonzero((both["source"] == "w16").to_numpy())
    pairs = screen_pairs(both, rows, policy)
    pairs["decision"] = [classify(r, policy) for _, r in pairs.iterrows()]
    pairs = pairs[pairs["decision"] != "none"].reset_index(drop=True)
    pairs = pairs[pairs["id_a"].str.startswith("w17:") != pairs["id_b"].str.startswith("w17:")]
    w16_side = np.where(pairs["id_a"].str.startswith("w16:"), pairs["id_a"], pairs["id_b"])
    pairs = pairs.assign(w16_id=[x[4:] for x in w16_side])
    confirmed = pairs[pairs["decision"] == "confirmed"]
    w16["overlap_excluded"] = w16["post_id"].isin(set(confirmed["w16_id"]))
    pool_plain = set(pool["teaser_plain"])
    pool_ids = set(cleaned["post_id"])
    summary = {
        "webis16_rows": int(len(w16)),
        "webis16_positive": int(w16["label"].sum()),
        "shared_ids": len(set(w16["post_id"]) & pool_ids),
        "exact_teaser_normalized": int(w16["teaser_plain"].isin(pool_plain).sum()),
        "exact_teaser_urls_stripped": int(pairs["exact_teaser"].sum()),
        "exact_title": int(pairs["exact_title"].sum()),
        "exact_body": int(pairs["exact_body"].sum()),
        "near_pairs_recorded": int(len(pairs)),
        "confirmed_pairs": int(len(confirmed)),
        "uncertain_pairs": int((pairs["decision"] == "uncertain").sum()),
        "excluded_webis16_rows": int(w16["overlap_excluded"].sum()),
        "retained_webis16_rows": int((~w16["overlap_excluded"]).sum()),
        "retained_positive": int(w16.loc[~w16["overlap_excluded"], "label"].sum()),
        "webis17_reference_rows": int(len(cleaned)),
        "webis16_pages_with_text": int((w16["body_norm"].str.len() > 0).sum()),
    }
    out = w16[["post_id", "post_text", "created_at", "target_title", "label", "overlap_excluded"]].copy()
    out["body_sha256"] = w16["body_norm"].map(lambda b: hashlib.sha256(b.encode("utf-8")).hexdigest())
    return out, summary, review_frame(pairs)


def build(root: Path, policy_path: Path, out_data: Path, out_splits: Path, out_audit: Path) -> dict:
    instances, truth = root / "data/raw/instances.jsonl", root / "data/raw/truth.jsonl"
    archive, w16_zip = root / "data/raw/clickbait17-train-170630.zip", root / "data/raw/corpus-webis-clickbait-16.zip"
    raw = build_raw_frame(instances, truth)
    cleaned, ledger = clean_with_ledger(raw)
    counts = ledger["reason"].value_counts()
    cleaning = {
        "raw_joined": len(raw),
        "empty_teaser": int(counts["empty_teaser"]),
        "repeated_teaser": int(counts["repeated_teaser"]),
        "repeated_article_title": int(counts["repeated_article_title"]),
        "retained": len(cleaned),
        "positive": int(cleaned["label"].sum()),
    }
    out_audit.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(out_audit / "exclusion_ledger.csv", index=False)

    policy = load_policy(policy_path)
    dev_pairs, dev_sha = dev_stage(cleaned, policy, out_audit)
    if dev_sha != policy["dev_review_sha256"]:
        raise ValueError("Development-month review log differs from the frozen policy record")

    all_rows = cleaned.reset_index(drop=True)
    later_idx = np.flatnonzero(~all_rows["year_month"].isin(DEV_MONTHS).to_numpy())
    later_pairs = pair_table(all_rows, later_idx, policy)
    pairs = pd.concat([dev_pairs, later_pairs], ignore_index=True)
    confirmed = pairs[pairs["decision"] == "confirmed"]

    grouped = assign_groups(cleaned, confirmed)
    excluded = set(grouped.loc[grouped["boundary_excluded"], "post_id"])
    audited = grouped[~grouped["boundary_excluded"]].reset_index(drop=True)

    log = review_frame(pairs)
    log[log["decision"] == "confirmed"].to_csv(out_audit / "pairs_confirmed.csv", index=False)
    log[log["decision"] == "uncertain"].to_csv(out_audit / "pairs_uncertain.csv", index=False)
    grouped.loc[grouped["boundary_excluded"], ["post_id", "year_month", "group_id", "group_representative", "label"]].sort_values("post_id").to_csv(
        out_audit / "boundary_exclusions.csv", index=False
    )

    out_data.mkdir(parents=True, exist_ok=True)
    keep = [
        "post_id", "post_text", "post_timestamp", "target_title", "article_group_key", "truth_class", "label",
        "truth_judgments", "truth_mean", "target_paragraphs", "year_month", "group_id", "boundary_excluded",
    ]
    grouped[keep].to_parquet(out_data / "posts.parquet", index=False)

    manifests = [
        add_group_ids(temporal_manifest(name, audited, *months), audited) for name, months in WINDOWS.items()
    ]
    w3 = next(m for m in manifests if m.name == "temporal_main")
    total = len(w3.train_ids) + len(w3.val_ids) + len(w3.test_ids)
    shares = {"train": len(w3.train_ids) / total, "val": len(w3.val_ids) / total, "test": len(w3.test_ids) / total}
    for seed in RANDOM_SEEDS:
        m = grouped_random_manifest_v5(f"random_grouped_seed{seed}", grouped, seed, shares)
        manifests.append(add_group_ids(m, grouped))
    for m in manifests:
        m.metadata["policy_sha256"] = policy["policy_sha256"]
        write_manifest(m, out_splits)

    w16_posts, w16_summary, w16_log = webis16_stage(root, cleaned, policy, w16_zip)
    w16_posts.to_parquet(out_data / "webis16.parquet", index=False)
    w16_log.to_csv(out_audit / "webis16_pairs.csv", index=False)

    eligibility = {}
    for name, (_, _, test) in WINDOWS.items():
        n = int(audited["year_month"].isin(test).sum())
        eligibility[name] = {"test_rows": n, "eligible": n >= MIN_TEST_ROWS, "minimum": MIN_TEST_ROWS}
    summary = {
        "cleaning": cleaning,
        "policy_sha256": policy["policy_sha256"],
        "policy_file_sha256": sha256_file(policy_path),
        "raw_sha256": {
            "instances.jsonl": sha256_file(instances),
            "truth.jsonl": sha256_file(truth),
            "clickbait17-train-170630.zip": sha256_file(archive),
            "corpus-webis-clickbait-16.zip": sha256_file(w16_zip),
        },
        "pairs": {k: int(v) for k, v in pairs["decision"].value_counts().sort_index().items()},
        "pairs_dev_stage": {k: int(v) for k, v in dev_pairs["decision"].value_counts().sort_index().items()},
        "boundaries": boundary_counts(pairs, cleaned, policy, excluded),
        "boundary_excluded_rows": len(excluded),
        "boundary_excluded_by_month": {k: int(v) for k, v in grouped[grouped["boundary_excluded"]].groupby("year_month").size().items()},
        "multi_post_groups": int((grouped.groupby("group_id").size() > 1).sum()),
        "cleaned_by_month": month_table(grouped),
        "audited_by_month": month_table(audited),
        "audited_rows": len(audited),
        "audited_positive": int(audited["label"].sum()),
        "test_eligibility": eligibility,
        "manifests": {m.name: {k: v for k, v in m.metadata.items() if k in ("train", "val", "test", "n_groups", "train_groups", "val_groups", "test_groups", "target_shares", "seed")} for m in manifests},
        "webis16": w16_summary,
    }
    write_json(out_audit / "audit_summary.json", summary)

    hashes = {}
    for label, folder in (("data", out_data), ("splits", out_splits), ("audit", out_audit)):
        for path in sorted(folder.glob("*")):
            if path.is_file() and path.name != "output_hashes.json":
                hashes[f"{label}/{path.name}"] = sha256_file(path)
    write_json(out_audit / "output_hashes.json", hashes)
    return summary
