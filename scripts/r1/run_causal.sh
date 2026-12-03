#!/usr/bin/env bash
set -euo pipefail
root=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
project=${PIPER_PROJECT:-/root/autodl-tmp/piper-arm-test}
attempt=${1:?fresh run id}
[[ "$attempt" =~ ^[A-Za-z0-9_-]+$ ]]
run="$root/runs/r1/$attempt"
mkdir "$run"
exec > >(tee "$run/console.log") 2>&1
trap 'rc=$?; date --iso-8601=seconds > "$run/finished_at"; echo "$rc" > "$run/exit_code"' EXIT
date --iso-8601=seconds > "$run/started_at"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
cd "$project"
sha256sum configs/r1/causal.json scripts/r1/causal.py
python="${R1_CAUSAL_PYTHON:-$root/envs/r1-causal/bin/python}"
"$python" -c 'import numpy,sys; print(sys.version,numpy.__version__); assert numpy.__version__=="2.3.2"'
cmd=("$python" scripts/r1/causal.py --src "$root/upstream/neuralactuator/NeuralActuator" --out "$run/result" --manifest "$run/manifest" --config configs/r1/causal.json)
printf '%q ' "${cmd[@]}" | tee "$run/command.txt"
printf '\n' | tee -a "$run/command.txt"
"$python" scripts/r1/resources.py "$run/resources.json" taskset -c "${R1_CAUSAL_CPUS:-46,47}" "${cmd[@]}"
