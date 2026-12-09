"""Assign the proposal's 40/80 validation/test split to the question set.

Proposal section 4 calibrates every threshold on a 40-item validation split
and measures on the remaining 80. Those 40 items have to be *named* in the
dataset rather than redrawn per run: a split that moves between runs makes
two numbers in the report incomparable, and the leakage check of the Phase 2
rubric has nothing to check if no split is recorded.

The draw is class-stratified, so each split holds the 60/30/30 proportions of
the whole set, and it is seeded with the same seed the protocol uses
(src.protocol.SPLIT_SEED = 42), so this script reproduces the identical split
on any machine and in any numpy version that keeps `permutation` stable.

    python scripts/assign_splits.py --dry-run     # show the draw, write nothing
    python scripts/assign_splits.py               # write questions.json

Re-running is idempotent: the same seed draws the same split. An item that
already carries a split keeps it unless --force is given, so a split published
to the team is never silently reshuffled by a later run.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from scripts.adjudicate import load, save  # noqa: E402
from src.protocol import SPLIT_SEED  # noqa: E402


def draw(items, seed=SPLIT_SEED, target=None):
    """Class-stratified validation ids, drawn once at `seed`.

    The per-class quota is proportional and rounded, then the remainder (if
    rounding does not land on the target) goes to the largest class, so the
    split size is exactly the planned one and the class shares stay within one
    item of the whole set's.
    """
    target = target or config.EXPECTED_SPLIT_COUNTS["validation"]
    by_class = {}
    for item in items:
        by_class.setdefault(item["answerability"], []).append(item["id"])

    quota = {}
    for klass in sorted(by_class):
        quota[klass] = int(round(target * len(by_class[klass]) / len(items)))
    short = target - sum(quota.values())
    if short:
        biggest = max(sorted(by_class), key=lambda k: len(by_class[k]))
        quota[biggest] += short

    rng = np.random.default_rng(seed)
    validation = []
    for klass in sorted(by_class):
        members = np.array(sorted(by_class[klass]))
        validation.extend(rng.permutation(members)[: quota[klass]].tolist())
    return set(validation), quota


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print the draw, write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite splits already assigned")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args(argv)

    data = load(config.QUESTIONS_FILE)
    items = data["items"]
    already = [i["id"] for i in items if i.get("split") in config.SPLITS]
    if already and not args.force:
        raise SystemExit(
            f"{len(already)} of {len(items)} items already carry a split; "
            f"pass --force to redraw all of them"
        )

    validation, quota = draw(items, seed=args.seed)
    for item in items:
        item["split"] = "validation" if item["id"] in validation else "test"

    counts = Counter(i["split"] for i in items)
    print(f"seed {args.seed}, {len(items)} items, per-class validation quota {dict(quota)}")
    for split in config.SPLITS:
        members = [i for i in items if i["split"] == split]
        shares = {
            klass: round(sum(1 for i in members if i["answerability"] == klass) / len(members), 3)
            for klass in config.ANSWERABILITY_CLASSES
        }
        expected = config.EXPECTED_SPLIT_COUNTS.get(split)
        flag = "" if expected in (None, len(members)) else f"  (the plan has {expected})"
        print(f"  {split:<11} {len(members):>4} items, class shares {shares}{flag}")
    print("validation ids: " + " ".join(sorted(validation)))

    if args.dry_run:
        print("\n--dry-run: questions.json not written")
        return 0
    save(config.QUESTIONS_FILE, data)
    print(f"\nwrote {config.QUESTIONS_FILE} ({counts['validation']}/{counts['test']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
