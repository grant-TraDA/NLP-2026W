#!/usr/bin/env bash
# Download the public datasets used by the PoC and the EDA (about 390 MB), then verify them.
# HotpotQA (CC BY-SA 4.0) from the Hugging Face parquet export;
# GraphRAG-Bench Novel questions and corpus (MIT) from the dataset repository.
# Runs in bash on macOS, Linux and Windows (Git Bash or WSL).
#
# data/raw/SHA256SUMS holds the hashes of the files we used (committed with the PoC runs, 17-18 Nov 2026).
# If a hash differs, the source has changed since then: our numbers may not reproduce.
# Regenerate the list on purpose with:  scripts/download_data.sh --rehash
set -euo pipefail
RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW"
cd "$RAW"

HF=https://huggingface.co/datasets
fetch() {  # url  target
  if [ -s "$2" ]; then echo "exists: $2"; else echo "get: $2"; curl -fsSL -o "$2" "$1"; fi
}
fetch "$HF/hotpotqa/hotpot_qa/resolve/refs%2Fconvert%2Fparquet/distractor/validation/0000.parquet" hotpot_dev.parquet
fetch "$HF/hotpotqa/hotpot_qa/resolve/refs%2Fconvert%2Fparquet/distractor/train/0000.parquet"      hotpot_train_0.parquet
fetch "$HF/hotpotqa/hotpot_qa/resolve/refs%2Fconvert%2Fparquet/distractor/train/0001.parquet"      hotpot_train_1.parquet
fetch "$HF/GraphRAG-Bench/GraphRAG-Bench/resolve/main/Datasets/Questions/novel_questions.json"     grb_novel_questions.json
fetch "$HF/GraphRAG-Bench/GraphRAG-Bench/resolve/main/Datasets/Corpus/novel.json"                  grb_novel_corpus.json

FILES="grb_novel_corpus.json grb_novel_questions.json hotpot_dev.parquet hotpot_train_0.parquet hotpot_train_1.parquet"
if command -v sha256sum >/dev/null 2>&1; then SHA="sha256sum"; else SHA="shasum -a 256"; fi

if [ "${1:-}" = "--rehash" ] || [ ! -s SHA256SUMS ]; then
  # shellcheck disable=SC2086
  $SHA $FILES > SHA256SUMS
  echo "wrote SHA256SUMS"
else
  # shellcheck disable=SC2086
  if $SHA -c SHA256SUMS; then
    echo "all files match the versions used in the report"
  else
    echo "WARNING: a file differs from the version used in the report (see above)" >&2
    exit 1
  fi
fi
echo "done"
