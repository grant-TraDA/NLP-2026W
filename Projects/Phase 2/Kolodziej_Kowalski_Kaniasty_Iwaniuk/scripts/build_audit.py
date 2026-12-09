#!/usr/bin/env python3
"""Build the v5 audited data, overlap audit and manifests."""
import argparse
import json
import tempfile
from pathlib import Path

from clickbait.audit_build import build, freeze_policy
from clickbait.audit_clean import clean_with_ledger
from clickbait.config import repo_root
from clickbait.dataset import build_raw_frame

POLICY = "configs/overlap_policy_v5.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-policy", action="store_true", help="screen Dec-Jan only and write the policy file")
    parser.add_argument("--verify", action="store_true", help="rebuild in a temporary folder and compare output hashes")
    args = parser.parse_args()
    root = repo_root()
    policy_path = root / POLICY
    out = {
        "data": root / "data/processed_v5",
        "splits": root / "data/splits_v5",
        "audit": root / "results/audit",
    }
    if args.freeze_policy:
        raw = build_raw_frame(root / "data/raw/instances.jsonl", root / "data/raw/truth.jsonl")
        cleaned, _ = clean_with_ledger(raw)
        out["audit"].mkdir(parents=True, exist_ok=True)
        policy = freeze_policy(cleaned, policy_path, out["audit"])
        print(json.dumps({k: policy[k] for k in ("dev_rows", "dev_pairs", "policy_sha256")}, indent=2))
        return
    if args.verify:
        with tempfile.TemporaryDirectory(dir=root / "results") as tmp:
            tmp = Path(tmp)
            build(root, policy_path, tmp / "data", tmp / "splits", tmp / "audit")
            expected = json.loads((out["audit"] / "output_hashes.json").read_text())
            actual = json.loads((tmp / "audit" / "output_hashes.json").read_text())
            if expected != actual:
                diff = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
                raise SystemExit(f"Hash mismatch: {diff}")
            print(f"Verified {len(actual)} outputs identical")
        return
    summary = build(root, policy_path, out["data"], out["splits"], out["audit"])
    print(json.dumps({k: summary[k] for k in ("cleaning", "pairs", "boundary_excluded_rows", "audited_by_month", "test_eligibility", "webis16")}, indent=2))


if __name__ == "__main__":
    main()
