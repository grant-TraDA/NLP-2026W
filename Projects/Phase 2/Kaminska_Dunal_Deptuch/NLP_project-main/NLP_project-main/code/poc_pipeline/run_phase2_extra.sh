#!/usr/bin/env bash
# Phase 2 extra runs on Kaggle (2x T4): Job A (Qwen controls) + Job B (committee repeat), one kernel.
#
#   ./run_phase2_extra.sh            # build requests, push bundle + kernel, wait, download, analyse
#   ./run_phase2_extra.sh mock       # local, no GPU: mock backend (pipeline test only)
#
# Prompts are frozen at tag poc-prompts-v2. Needs ../../.venv (README) and a Kaggle token in ~/.kaggle.
# Outputs: ../../results/phase2_extra/run/  (raw/, logs/ with VRAM and CPU RAM traces, manifest.json)
set -euo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
KAGGLE=../../.venv/bin/kaggle
MODE=${1:-kaggle}
RUN_ID=phase2-extra
OUT=../../results/phase2_extra/run
KUSER=${KAGGLE_USER:-$($PY -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])' 2>/dev/null || echo deptuchmateusz)}
export KAGGLE_USER=$KUSER

$PY phase2_extra/build_extra.py --out "$OUT"            # requests + m2_wrong_map.csv (needs the HF test.json)
if [[ $MODE == mock ]]; then
  $PY phase2_extra/run_extra.py --run-dir "${OUT}_mock" --requests-from "$OUT/requests" --backend mock
  exit 0
fi
$PY kaggle/prepare_kaggle.py --run-id "$RUN_ID" --models qwen,internvl,kimi --entry run_extra
$KAGGLE datasets version -p kaggle/build/dataset -m "bundle for $RUN_ID" -q \
  || $KAGGLE datasets create -p kaggle/build/dataset -q
until $KAGGLE datasets status "$KUSER/attackviz-poc-bundle" | grep -q ready; do sleep 15; done
$KAGGLE kernels push -p "kaggle/build/kernel_$RUN_ID"
SLUG=$KUSER/attackviz-poc-$RUN_ID
while true; do
  S=$($KAGGLE kernels status "$SLUG"); echo "$(date +%H:%M) $S"
  grep -qiE "complete|error|cancel" <<<"$S" && break; sleep 300
done
mkdir -p "$OUT/_kaggle"
$KAGGLE kernels output "$SLUG" -p "$OUT/_kaggle" -o
cp -R "$OUT/_kaggle/$RUN_ID/." "$OUT/"
$PY phase2_extra/analyze_extra.py
