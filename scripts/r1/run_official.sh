#!/usr/bin/env bash
# Each working directory owns its own outputs; the upstream entry points keep their original cwd layout.
set -euo pipefail
mode=${1:?release, train, periodic, best_test, best_val or final}
attempt=${2:?fresh run name}
root=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
src="$root/upstream/neuralactuator/NeuralActuator"
runs="$root/runs/r1"
run="$runs/$attempt"
source_sha=$(git -C "$src" rev-parse HEAD)
[[ "$source_sha" = 541a93aac4368e73883e86a51f31a7add6bde059 ]]
[[ "$attempt" =~ ^[A-Za-z0-9_-]+$ ]]
mkdir "$run"
exec > >(tee "$run/console.log") 2>&1
trap 'rc=$?; date --iso-8601=seconds > "$run/finished_at"; echo "$rc" > "$run/exit_code"' EXIT
date --iso-8601=seconds > "$run/started_at"
export PATH="$root/envs/r1/bin:/usr/local/cuda-12.8/bin:$PATH"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/local/cuda-12.8
export JAX_COMPILATION_CACHE_DIR="$root/envs/cache/r1-jax"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
libdirs=$(python -c "import sysconfig,glob; print(':'.join(glob.glob('/root/miniconda3/lib/python3.12/site-packages/nvidia/*/lib')))")
export LD_LIBRARY_PATH="$libdirs:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
cd "$run"
for entry in robot scripts models configs data train_actuator_diffsim.py evaluate_actuator.py; do
    [[ -e "$src/$entry" ]]
    ln -s "$src/$entry" "$entry"
done
mkdir outputs
case "$mode" in
    release) weight="$root/data/r1/weights/omx_pick_place.pkl"
             echo 'ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd  '"$weight" | sha256sum -c -
             cmd=(bash scripts/eval_pick_place.sh "$weight" 0) ;;
    train) cmd=(bash scripts/train_pick_place.sh 0) ;;
    periodic)
        snapshot="$runs/${3:?frozen progress snapshot name}"
        weight=$(python - "$snapshot" <<'PY'
import hashlib,json,sys
from pathlib import Path
directory = Path(sys.argv[1])
receipt = json.loads((directory/"checkpoint_receipt.json").read_text())
path = directory/receipt["model"]
assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
print(path)
PY
)
        cmd=(bash scripts/eval_pick_place.sh "$weight" 0) ;;
    best_test|best_val|final)
        trained="$runs/${3:?successful training run}"
        [[ "$(cat "$trained/exit_code")" = 0 ]]
        suffix="_$mode"
        [[ "$mode" != final ]] || suffix=""
        weight="$trained/outputs/pick_place_params$suffix.pkl"
        test -s "$weight"
        cmd=(bash scripts/eval_pick_place.sh "$weight" 0) ;;
    *) exit 2 ;;
esac
[[ -z "${weight:-}" ]] || sha256sum "$weight" | tee checkpoint.sha256
sha256sum configs/pick_place.yaml | tee config.sha256
printf '%q ' "${cmd[@]}" | tee command.txt
printf '\n' | tee -a command.txt
python -c 'import jax, importlib.metadata as m; print(jax.devices()); print({p:m.version(p) for p in ("jax","jaxlib","flax","mujoco","mujoco-mjx","optax","torch")}); assert jax.default_backend()=="gpu"'
python "${PIPER_PROJECT:-/root/autodl-tmp/piper-arm-test}/scripts/r1/resources.py" resources.json taskset -c "${R1_CPUS:-40-45}" "${cmd[@]}"
if [[ "$mode" = train ]]; then test -s outputs/pick_place_params.pkl; else test -s outputs/pick_place_eval.json; fi
