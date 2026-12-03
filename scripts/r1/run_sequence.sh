#!/usr/bin/env bash
# Run the released checkpoint before official scratch training, then evaluate each selection separately.
set -euo pipefail
tag=${1:?new sequence name}
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]]
root=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
project=${PIPER_PROJECT:-/root/autodl-tmp/piper-arm-test}
while tmux has-session -t piper-r1-env 2>/dev/null; do sleep 15; done
run="$project/scripts/r1/run_official.sh"
bash "$run" release "release_$tag"
bash "$run" train "official_train_$tag"
for selector in best_test best_val final; do
    bash "$run" "$selector" "${selector}_$tag" "official_train_$tag"
done
