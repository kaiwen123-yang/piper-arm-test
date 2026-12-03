#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
cd "${PIPER_PROJECT_ROOT:-/root/autodl-tmp/piper-arm-test}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
test -s configs/r3/command1_amendment.json
for mode in state-command1 wrist-command1; do
  if ! test -s "$base/runs/r3/$mode/test.json"; then
    "$base/envs/r3/bin/python" -u scripts/r3/learn.py "$base/data/r3/cache" data_manifests/r3/episodes.json configs/r3/protocol.json "$base/runs/r3/$mode" "$mode" 2>&1 | tee "$base/runs/r3/$mode.log"
  fi
done
"$base/envs/r3/bin/python" scripts/r3/command1_references.py "$base/data/r3/cache" data_manifests/r3/episodes.json reports/r3/command1_references.json
