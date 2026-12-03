#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
repo=${PIPER_PROJECT_ROOT:-/root/autodl-tmp/piper-arm-test}
cd "$repo"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$base/upstream/droid_policy"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$base/data/r3/backbones"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$HF_HOME/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
while ! test -s "$repo/data_manifests/r3/backbone_objects.json" || ! test -s "$base/runs/r3/pip-freeze-native.txt"; do sleep 10; done
generated=("$base"/runs/r3/native-config/json/*.json)
if [[ ${#generated[@]} != 1 || ! -f "${generated[0]}" ]]; then
  echo "Expected one native configuration from the frozen DROID generator" >&2; exit 1
fi
"$base/envs/r3-native/bin/python" -u scripts/r3/native_policy.py configs/r3/protocol.json "${generated[0]}" "$base/data/r3/cache" data_manifests/r3/episodes.json "$base/runs/r3/native-exterior" 2>&1 | tee "$base/runs/r3/native-exterior.log"
