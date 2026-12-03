#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
repo=${PIPER_PROJECT_ROOT:-/root/autodl-tmp/piper-arm-test}
output="$base/runs/r3/r3-research-models.tar.gz"
items=()
for run in wrist-policy state-response wrist-response state-command1 wrist-command1; do
  for file in best.pt latest-training-state.pt history.json normalization.json test.json; do items+=("$run/$file"); done
  items+=("$run.log")
done
tar -czf "$output" -C "$base/runs/r3" "${items[@]}" -C "$repo" \
  configs/r3/protocol.json configs/r3/command1_amendment.json data_manifests/r3/episodes.json \
  reports/r3/response_check.json reports/r3/command1_references.json scripts/r3/learn.py \
  scripts/r3/response_check.py scripts/r3/command1_references.py
tar -tzf "$output" >/dev/null
sha256sum "$output"
