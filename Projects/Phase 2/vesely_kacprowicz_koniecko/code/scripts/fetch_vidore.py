"""Fetch and verify the public fallback corpus (ViDoRe v3, computer_science).

Most of the subset is already in this repository: the OCR text layer, the
queries, the qrels, the document metadata and both cached retrieval runs. A
fresh clone therefore runs the textual configuration with no download at all.

What this script adds is the one part git cannot hold: the corpus shards with
the page *images* (489 MB over two files, both above GitHub's 100 MB per-file
limit). Fetch them only if you need the page images -- the visual B2 arm.

Every file is checked against the SHA-256 recorded in
``data/vidore_v3/MANIFEST.json``. Those four upstream hashes are the inputs
recorded in both cached runs' provenance, so a clean verify proves the corpus
on disk is the one the caches were built from.

    python scripts/fetch_vidore.py                # fetch the images, then verify
    python scripts/fetch_vidore.py --verify-only  # hash-check what is on disk
    python scripts/fetch_vidore.py --all          # also re-fetch the small parquet
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "vidore_v3" / "MANIFEST.json"


def load_manifest():
    if not MANIFEST.exists():
        sys.exit(f"missing {MANIFEST}; it is tracked in git, so this clone is incomplete")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(base, files, label):
    """Hash every file of one manifest group that is present on disk."""
    ok = missing = bad = 0
    for relative, record in files.items():
        path = base / relative
        if not path.exists():
            missing += 1
            print(f"  -- {relative}: absent ({record['bytes'] / 1048576:.1f} MB)")
            continue
        actual = sha256(path)
        if actual == record["sha256"]:
            ok += 1
            print(f"  ok {relative}")
        else:
            bad += 1
            print(f"  !! {relative}: SHA-256 mismatch")
            print(f"       expected {record['sha256']}")
            print(f"       actual   {actual}")
    print(f"{label}: {ok} verified, {missing} absent, {bad} corrupt")
    return bad


def fetch(manifest, base, patterns):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("fetching needs huggingface_hub: pip install -r requirements.txt")

    upstream = manifest["upstream"]
    print(f"downloading {upstream['dataset']} at {upstream['revision'][:12]} -> {base}")
    print("the corpus shards carry one page image per row; this is a ~489 MB download")
    snapshot_download(
        repo_id=upstream["dataset"],
        repo_type=upstream["repo_type"],
        revision=upstream["revision"],
        allow_patterns=patterns,
        local_dir=str(base),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-only", action="store_true",
                        help="hash what is on disk, download nothing")
    parser.add_argument("--all", action="store_true",
                        help="also re-fetch the small parquet files already in git")
    args = parser.parse_args()

    manifest = load_manifest()
    upstream = manifest["upstream"]
    base = ROOT / "data" / "vidore_v3" / upstream["subset"]

    if not args.verify_only:
        patterns = upstream["allow_patterns"] if args.all else ["corpus/*.parquet"]
        base.mkdir(parents=True, exist_ok=True)
        fetch(manifest, base, patterns)

    print("\nupstream files (from the dataset):")
    bad = verify(base, upstream["files"], "upstream")
    print("\nderived files (built elsewhere, committed here):")
    bad += verify(base, manifest["derived"]["files"], "derived")

    if bad:
        print("\nsome files do not match the manifest; delete them and fetch again")
        return 1
    print("\neverything present matches the manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
