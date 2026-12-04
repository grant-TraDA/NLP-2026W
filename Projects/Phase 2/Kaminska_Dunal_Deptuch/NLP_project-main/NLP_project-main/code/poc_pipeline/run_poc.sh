#!/usr/bin/env bash
# End-to-end PoC: package -> Kaggle GPU run -> download -> grade -> analyse.
#
#   ./run_poc.sh smoke 2      # smoke test: 2 items, all models, both judges + judge check
#   ./run_poc.sh full         # all 136 questions of data/poc_qa/poc_qa.csv
#   ./run_poc.sh mock         # local, no GPU: mock backend (pipeline test only)
#
# Needs: ../../.venv with requirements (see README), Kaggle token in ~/.kaggle.
# Kaggle account: $KAGGLE_USER (default: username in ~/.kaggle/kaggle.json, as in prepare_kaggle.py).
set -euo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
KAGGLE=../../.venv/bin/kaggle
RUN_ID=${1:?run id: smoke|full|mock}
N_ITEMS=${2:-0}
MODELS=${MODELS:-qwen,internvl,kimi,judge}
KUSER=${KAGGLE_USER:-$($PY -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])' 2>/dev/null || echo deptuchmateusz)}
export KAGGLE_USER=$KUSER
OUT=../../results/poc/$RUN_ID

if [[ $RUN_ID == mock ]]; then
  rm -rf "$OUT"
  $PY run_all.py --run-dir "$OUT" --backend mock --models "$MODELS" --n-items "$N_ITEMS"   # 0 = all items
else
  EXTRA=""; if [[ $RUN_ID == smoke ]]; then EXTRA="--judge-check"; fi
  $PY kaggle/prepare_kaggle.py --run-id "$RUN_ID" --n-items "$N_ITEMS" --models "$MODELS" $EXTRA
  # private dataset: create on first use, new version afterwards
  $KAGGLE datasets version -p kaggle/build/dataset -m "bundle for $RUN_ID" -q \
    || $KAGGLE datasets create -p kaggle/build/dataset -q
  until $KAGGLE datasets status $KUSER/attackviz-poc-bundle | grep -q ready; do sleep 15; done
  $KAGGLE kernels push -p "kaggle/build/kernel_$RUN_ID"
  SLUG=$KUSER/attackviz-poc-$RUN_ID
  while true; do
    S=$($KAGGLE kernels status "$SLUG"); echo "$(date +%H:%M) $S"
    grep -qiE "complete|error|cancel" <<<"$S" && break; sleep 120
  done
  mkdir -p "$OUT/_kaggle"
  $KAGGLE kernels output "$SLUG" -p "$OUT/_kaggle" -o
  cp -R "$OUT/_kaggle/$RUN_ID/." "$OUT/"
fi
$PY grade.py --run-dir "$OUT"
$PY analyze.py --run-dir "$OUT"
echo "report: $OUT/REPORT.md"
