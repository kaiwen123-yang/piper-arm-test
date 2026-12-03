#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
repo=${PIPER_PROJECT_ROOT:-/root/autodl-tmp/piper-arm-test}
out="$base/runs/r3/native-exterior"
archive="$base/runs/r3/r3-native-exterior.tar.zst"
cd "$repo"
until test -s "$out/test.json"; do sleep 6; done
"$base/envs/r3-native/bin/python" scripts/r3/checkpoint_delta.py pack \
  --model "$out/best-ema.pt" --base "$base/data/r3/backbones/torch/hub/checkpoints/resnet50-0676ba61.pth" \
  --archive "$archive" --receipt "$repo/reports/r3/native_weight_receipt.json" \
  --evidence "$out/"*.json "$base/runs/r3/native-exterior.log" configs/r3/protocol.json \
  data_manifests/r3/backbone_objects.json data_manifests/r3/episodes.json scripts/r3/native_policy.py scripts/r3/checkpoint_delta.py
sha256sum "$archive"
