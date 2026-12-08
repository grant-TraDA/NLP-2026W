"""Step 12: generate the derived no-examples rubric (no-leak ablation of the LLM evaluator).

  uv run python scripts/12_derive_rubric_variant.py            # writes config/rubric/rubric_v2.0.0_noexamples.json
  uv run python scripts/12_derive_rubric_variant.py --check    # exit 1 if the file differs from the generator output

The derived file drops every positive/negative/boundary example of rubric v2.0.0 (they cite pilot_14
papers with labels and quotes) and keeps the definitions, applicability rules, decision trees and
criteria (rule in src/emnlp_audit/rubric_variants.py). It is never hand-edited; its SHA-256 is printed
here and recorded in every run's config.json (`rubric_sha256`). Use it with
`scripts/05_run_llm.py --rubric-examples none`.
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
import sys

from emnlp_audit import paths
from emnlp_audit.rubric_variants import build_noexamples_file, sha256_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-version", default="2.0.0")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    target, text, derived = build_noexamples_file(args.base_version)
    sha = sha256_bytes(text.encode("utf-8"))
    rel = paths.to_repo_relative(target)
    if args.check:
        ok = target.exists() and target.read_text(encoding="utf-8") == text
        print(f"{rel}: {'identical to generator output' if ok else 'DIFFERS from generator output'} (sha256 {sha})")
        sys.exit(0 if ok else 1)
    target.write_text(text, encoding="utf-8")
    d = derived["derived_from"]
    n_removed = sum(sum(v.values()) for v in d["n_examples_removed_per_item"].values())
    print(f"Wrote {rel}: rubric_version {derived['rubric_version']}, {n_removed} examples removed, "
          f"{len(d['scrub_substitutions'])} scrubbed terms; source sha256 {d['source_sha256']}")
    print(f"sha256 {sha}")


if __name__ == "__main__":
    main()
