"""Pilot summary: label distributions, pre/post-2022 comparison, rule-vs-LLM agreement,
token usage and full-corpus cost projection.

Usage rows from OpenRouter runs (prompt_tokens, completion_tokens, reasoning_tokens, cost) and from the
archived v1 Gemini-API run (promptTokenCount, candidatesTokenCount, thoughtsTokenCount) are both read.
Cost: the provider-reported `cost` when present, else tokens x list price from config/llm.toml.
"""

from collections import Counter, defaultdict

from emnlp_audit.evaluators.llm_config import load_llm_config, price_for

# Price of the archived v1 run (Gemini API direct, 2026-11-15), used only for that run.
V1_GEMINI_PRICE = {"input": 0.15e-6, "output": 0.60e-6}


def normalize_usage(u: dict) -> dict:
    """Common token/cost fields for OpenRouter and legacy Gemini-API usage rows."""
    if "promptTokenCount" in u:
        return {"prompt": u.get("promptTokenCount", 0), "completion": u.get("candidatesTokenCount", 0),
                "reasoning": u.get("thoughtsTokenCount", 0), "cost": None, "latency": u.get("latency_sec", 0.0),
                "reasoning_in_completion": False}
    return {"prompt": u.get("prompt_tokens") or 0, "completion": u.get("completion_tokens") or 0,
            "reasoning": u.get("reasoning_tokens") or 0, "cost": u.get("cost"), "latency": u.get("latency_sec") or 0.0,
            "reasoning_in_completion": True}  # OpenRouter completion_tokens include reasoning tokens


def summarize(llm_evals: list[dict], rule_evals: list[dict], usage_stats: list[dict], corpus_counts: dict,
              model: str | None = None) -> dict:
    total_corpus_papers = sum(v["Total"] for v in corpus_counts.values())

    # 1. Per-item distribution (LLM evaluator)
    by_item_status = defaultdict(Counter)
    by_item_compliance = defaultdict(Counter)
    by_era_item = defaultdict(lambda: defaultdict(Counter))

    # Only records with a non-empty quote can be verified (an empty quote counts as "verified" in the records).
    quoted = [e for e in llm_evals if (e.get("evidence_quote") or "").strip()]
    quote_verified_count = sum(1 for e in quoted if e.get("quote_verified_in_text"))

    for e in llm_evals:
        iid = e["item_id"]
        era = "2020-2021 (Pre-mandate)" if int(e["year"]) < 2022 else "2022-2026 (Post-mandate)"
        by_item_status[iid][e["evidence_status"]] += 1
        by_item_compliance[iid][e["derived_compliance"]] += 1
        by_era_item[iid][era][e["evidence_status"]] += 1

    # 2. Rule vs LLM agreement
    rule_map = {(r["anthology_id"], r["item_id"]): r for r in rule_evals}
    agreements_status = 0
    agreements_compliance = 0
    disagreements = []

    for l in llm_evals:
        r = rule_map.get((l["anthology_id"], l["item_id"]))
        if not r:
            continue
        if r["evidence_status"] == l["evidence_status"]:
            agreements_status += 1
        else:
            disagreements.append({
                "anthology_id": l["anthology_id"],
                "year": l["year"],
                "item_id": l["item_id"],
                "rule_status": r["evidence_status"],
                "llm_status": l["evidence_status"],
                "llm_quote": l["evidence_quote"][:140],
                "llm_justification": l["justification"],
            })
        if r["derived_compliance"] == l["derived_compliance"]:
            agreements_compliance += 1

    # 3. Token & latency statistics
    rows = [normalize_usage(u) for u in usage_stats if not u.get("skipped")]
    n_papers = len(rows) or 1
    total_prompt_tok = sum(r["prompt"] for r in rows)
    total_reasoning_tok = sum(r["reasoning"] for r in rows)
    total_out_tok = sum(r["completion"] + (0 if r["reasoning_in_completion"] else r["reasoning"]) for r in rows)
    total_latency = sum(r["latency"] for r in rows)
    if rows and all(r["cost"] is not None for r in rows):
        est_cost_pilot_usd, cost_source = sum(r["cost"] for r in rows), "provider-reported usage.cost"
    else:
        price = (price_for(load_llm_config(), model) if model else None) or V1_GEMINI_PRICE
        est_cost_pilot_usd = total_prompt_tok * price["input"] + total_out_tok * price["output"]
        cost_source = "tokens x list price"
    est_cost_full_standard = est_cost_pilot_usd * (total_corpus_papers / n_papers)

    return {
        "pilot_papers_count": n_papers,
        "total_evaluations": len(llm_evals),
        "n_records_with_quote": len(quoted),
        "n_quotes_verified_verbatim": quote_verified_count,
        "verbatim_quote_verification_rate": round(quote_verified_count / len(quoted), 4) if quoted else None,
        "rule_vs_llm_status_agreement": round(agreements_status / len(llm_evals), 4),
        "rule_vs_llm_compliance_agreement": round(agreements_compliance / len(llm_evals), 4),
        "per_item_evidence_status_counts": {k: dict(v) for k, v in by_item_status.items()},
        "per_item_derived_compliance_counts": {k: dict(v) for k, v in by_item_compliance.items()},
        "pre_vs_post_2022_status_counts": {
            k: {era: dict(cnt) for era, cnt in eras.items()} for k, eras in by_era_item.items()
        },
        "workload_and_cost_estimates": {
            "total_pilot_prompt_tokens": total_prompt_tok,
            "total_pilot_output_tokens_incl_reasoning": total_out_tok,
            "total_pilot_reasoning_tokens": total_reasoning_tok,
            "mean_prompt_tokens_per_paper": round(total_prompt_tok / n_papers, 1),
            "mean_output_tokens_per_paper": round(total_out_tok / n_papers, 1),
            "total_pilot_latency_sec": round(total_latency, 2),
            "mean_latency_sec_per_paper": round(total_latency / n_papers, 2),
            "pilot_cost_usd": round(est_cost_pilot_usd, 4),
            "pilot_cost_source": cost_source,
            "total_eligible_corpus_papers_2020_2026": total_corpus_papers,
            "projected_full_corpus_cost_usd": round(est_cost_full_standard, 2),
        },
        "notable_rule_vs_llm_disagreements": disagreements[:15],
    }
