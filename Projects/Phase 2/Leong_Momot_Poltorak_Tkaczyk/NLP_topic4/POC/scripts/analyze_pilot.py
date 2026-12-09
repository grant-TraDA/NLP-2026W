"""Reproduce corpus EDA and human agreement only when verified ratings exist."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from validate_annotations import read_records, validate
from prepare_documents import resolve_path

ROOT = Path(__file__).resolve().parents[1]


def peak_memory_mib():
    if platform.system() != "Windows":
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(value / (1024 * 1024 if platform.system() == "Darwin" else 1024), 2)
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return round(counters.PeakWorkingSetSize / 1024 ** 2, 2)


def csv_output(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    start = time.perf_counter()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with (ROOT / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    preparation_path = results / "preparation.json"
    preparation = json.loads(preparation_path.read_text(encoding="utf-8")) if preparation_path.exists() else {}
    prepared = {r["paper_id"]: r for r in preparation.get("papers", [])}
    eda_rows = []
    actual_hashes = Counter()
    stale_preparation = []
    for row in manifest:
        source = resolve_path(row["source_pdf"])
        sha = hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else ""
        if sha:
            actual_hashes[sha] += 1
        p = prepared.get(row["paper_id"], {})
        if p and p.get("source_sha256") != sha:
            stale_preparation.append(row["paper_id"])
            p = {}
        eda_rows.append({"paper_id": row["paper_id"], "venue": row["venue"], "year": row["year"], "sample_role": row["sample_role"], "pages": p.get("pages", ""), "text_characters": p.get("text_characters", ""), "source_bytes": source.stat().st_size if source.exists() else 0, "source_hash_matches": sha == row.get("sha256"), "masked_pages": ";".join(map(str, p.get("masked_pdf_pages", []))), "candidate_count": p.get("evidence_candidates", 0)})
    csv_output(results / "corpus_eda.csv", eda_rows, list(eda_rows[0]) if eda_rows else ["paper_id"])
    paths = sorted((ROOT / "annotation" / "per_rater").glob("rater_*.xlsx"))
    validation = validate(paths, ROOT / "annotation" / "assignments.csv")
    (results / "annotation_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    pairs = defaultdict(list)
    submitted = Counter()
    valid_keys = {tuple(key) for key in validation.get("valid_record_keys", [])}
    for path in paths:
        _, records = read_records(path)
        for raw in records:
            row = {k: str(v).strip() if v is not None else "" for k, v in raw.items()}
            if (row.get("slot_id"), row.get("criterion"), row.get("rater")) in valid_keys:
                pairs[(row["paper_id"], row["criterion"])].append(row)
                submitted[row["rater"]] += 1
    agreement = []
    for criterion in "LDEH":
        matching = [r for (pid, c), r in pairs.items() if c == criterion and len(r) == 2 and r[0]["rater"] != r[1]["rater"]]
        # Invalid submissions must not silently become reported measurements.
        if validation["errors"] or stale_preparation or any(not r["source_hash_matches"] for r in eda_rows):
            matching = []
        agree = sum(r[0]["final_label"] == r[1]["final_label"] for r in matching)
        exposure = sum(any(r.get("declaration_exposure") == "YES" for r in pair) for pair in matching)
        label_counts = Counter(r["final_label"] for pair in matching for r in pair)
        n = sum(label_counts.values())
        expected_disagreement = (n*n - sum(v*v for v in label_counts.values())) / (n*(n-1)) if n > 1 else 0
        observed_disagreement = (len(matching)-agree)/len(matching) if matching else 0
        alpha = 1-observed_disagreement/expected_disagreement if expected_disagreement else None
        agreement.append({"criterion": criterion, "paired_cases": len(matching), "agreeing_cases": agree, "raw_agreement": agree/len(matching) if matching else "", "nominal_alpha": alpha if alpha is not None else "", "alpha_note": "" if alpha is not None else "Undefined: no paired data or no label variation", "declaration_exposed_pairs": exposure})
    csv_output(results / "human_agreement.csv", agreement, list(agreement[0]))
    ids = [r["paper_id"] for r in manifest]
    lengths = [r["pages"] for r in eda_rows if isinstance(r["pages"], int)]
    summary = {
        "paper_count": len(manifest), "prepared_count": sum("pages" in r for r in prepared.values()),
        "duplicate_ids": [k for k, v in Counter(ids).items() if v > 1],
        "duplicate_source_hashes": [k for k, v in actual_hashes.items() if v > 1],
        "source_hash_mismatches": [r["paper_id"] for r in eda_rows if not r["source_hash_matches"]],
        "stale_preparation": stale_preparation,
        "venue_year_counts": dict(Counter(f"{r['venue']}-{r['year']}" for r in manifest)),
        "page_length": {"min": min(lengths), "median": statistics.median(lengths), "max": max(lengths)} if lengths else {},
        "completed_human_ratings": sum(submitted.values()), "submitted_by_rater": dict(submitted),
        "human_metrics_status": "INVALID_INPUT" if validation["errors"] or stale_preparation or any(not r["source_hash_matches"] for r in eda_rows) else "NO_HUMAN_RESULTS_YET" if not any(r["paired_cases"] for r in agreement) else "PILOT_RESULTS_ONLY",
        "leakage_check": "All collected papers are development. No held-out evaluation sample has been collected; future overlap check remains required.",
        "external_comparison": "ConfReady supplies declarations, not independent content labels. Compare schema and checklist availability; do not compare its response frequencies to pilot completeness as equivalent outcomes.",
        "model_training": "None. BM25 retrieves evidence candidates; no compliance classifier has been evaluated.",
        "runtime_seconds": round(time.perf_counter()-start, 3), "peak_process_memory_mib": peak_memory_mib(),
        "python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
        "preparation_runtime_seconds": preparation.get("elapsed_seconds"),
    }
    (results / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if validation["errors"] or summary["source_hash_mismatches"] or stale_preparation:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
