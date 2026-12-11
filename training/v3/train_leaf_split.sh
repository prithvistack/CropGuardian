#!/bin/bash
# The full retrain on the leaf-grouped dataset, in order. Safe to stop (Ctrl-C) and run again:
# finished steps are skipped and an interrupted one resumes after its last completed epoch.
#   1 preflight    GPU, dataset and leak checks, plus a few timed steps
#   2 v3           10 -> 15 classes, from artifacts/cropguardian_v2s_best.keras
#   3 v3_ext       more epochs, half of the draws from field photos
#   4 v3_crop      fine-tuning on YOLO leaf crops, with extra healthy field leaves
#   5 analysis     test-set report and a comparison with the deployed model, in artifacts/v3_crop_analysis/
# The deployed v3_ext is never written to: everything goes to models/efficientnetv2_classifier/leaf_split/,
# and the run won't start unless the v3_ext backup is intact.
# Usage, from anywhere:  caffeinate -i bash training/v3/train_leaf_split.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
RUNS=models/efficientnetv2_classifier/leaf_split

step() {  # step <run folder> <script and arguments>
  local state="$RUNS/$1/state.json"; shift
  if [ ! -f "$state" ]; then
    $PY "$@"
  elif $PY -c "import json, sys; sys.exit(not json.load(open('$state'))['finished'])"; then
    echo "Already finished: $*"
  else
    $PY "$@" --resume
  fi
}

(cd model_backups/v3_ext_2026-12-11 && shasum -a 256 -c --quiet SHA256SUMS) || {
  echo "The v3_ext backup in model_backups/ is missing or damaged; not starting."; exit 1; }
echo "OK: v3_ext backup is intact"
$PY training/v3/preflight.py
step v3 training/v3/train_v3.py
step v3_ext training/v3/train_v3.py --extend
step v3_crop training/v3/train_v3_crop.py
$PY training/v3/analyze_v3_ext.py
$PY training/v3/compare_to_deployed.py
