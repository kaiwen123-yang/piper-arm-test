#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
repo=${PIPER_PROJECT_ROOT:-/root/autodl-tmp/piper-arm-test}
cd "$repo"
until test -s data_manifests/r3/episodes.json; do sleep 10; done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
for mode in wrist-policy state-response wrist-response; do
  if test -s "$base/runs/r3/$mode/test.json"; then continue; fi
  "$base/envs/r3/bin/python" -u scripts/r3/learn.py "$base/data/r3/cache" data_manifests/r3/episodes.json configs/r3/protocol.json "$base/runs/r3/$mode" "$mode" 2>&1 | tee "$base/runs/r3/$mode.log"
done
