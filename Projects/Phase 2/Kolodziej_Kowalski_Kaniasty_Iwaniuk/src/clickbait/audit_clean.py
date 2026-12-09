"""Exact cleaning for the v5 data: one pass produces both the cleaned rows and the ledger."""

from __future__ import annotations

import pandas as pd

from clickbait.dataset import article_group_key, normalize_teaser

LEDGER_COLUMNS = ["post_id", "retained_post_id", "reason", "stage", "label"]


def body_text(paragraphs) -> str:
    parts = [str(p) for p in (paragraphs if paragraphs is not None else []) if p is not None]
    return " ".join(parts).strip()


def clean_with_ledger(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop empty and repeated teasers, then repeated normalized titles (timestamp, then post ID)."""
    work = raw.copy()
    work["teaser_norm"] = work["post_text"].map(normalize_teaser)
    work["article_group_key"] = [
        article_group_key(title, post_id) for title, post_id in zip(work["target_title"], work["post_id"], strict=True)
    ]
    work = work.sort_values(["post_timestamp", "post_id"], kind="mergesort").reset_index(drop=True)

    teaser_rep: dict[str, str] = {}
    title_rep: dict[str, str] = {}
    records = []
    keep = []
    for row in work.itertuples(index=False):
        if not row.teaser_norm:
            stage, reason, rep = "empty_teaser", "empty_teaser", ""
        elif row.teaser_norm in teaser_rep:
            stage, reason, rep = "teaser_dedupe", "repeated_teaser", teaser_rep[row.teaser_norm]
        else:
            teaser_rep[row.teaser_norm] = row.post_id
            if row.article_group_key in title_rep:
                stage, reason, rep = "article_dedupe", "repeated_article_title", title_rep[row.article_group_key]
            else:
                title_rep[row.article_group_key] = row.post_id
                stage, reason, rep = "retained", "retained", row.post_id
        keep.append(stage == "retained")
        records.append((row.post_id, rep, reason, stage, int(row.label)))

    ledger = pd.DataFrame(records, columns=LEDGER_COLUMNS)
    cleaned = work.loc[keep].reset_index(drop=True)
    cleaned["title_norm"] = cleaned["target_title"].map(
        lambda t: normalize_teaser(str(t)) if t is not None else ""
    )
    cleaned["body"] = cleaned["target_paragraphs"].map(body_text)
    cleaned["body_norm"] = cleaned["body"].map(normalize_teaser)
    cleaned["year_month"] = cleaned["post_timestamp"].dt.strftime("%Y-%m")
    return cleaned, ledger
