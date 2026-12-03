#!/usr/bin/env bash
# Recreate the d54 checkout and environment from known inputs on an AutoDL base image.
set -euo pipefail
root=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
upstream="$root/upstream/neuralactuator"
venv="$root/envs/r1"
weights="$root/data/r1/weights"
pin=541a93aac4368e73883e86a51f31a7add6bde059
if [[ -f /etc/network_turbo ]]; then source /etc/network_turbo >/dev/null; fi
mkdir -p "$root/upstream" "$root/envs" "$weights" "$root/runs/r1"
if [[ ! -d "$upstream/.git" ]]; then
    git init "$upstream"
    git -C "$upstream" remote add origin https://github.com/Frank-ZY-Dou/Dynamics-Modeling.git
    git -C "$upstream" fetch --depth=1 --filter=blob:none origin "$pin"
    git -C "$upstream" sparse-checkout init --no-cone
    cat > "$upstream/.git/info/sparse-checkout" <<'PATTERNS'
/NeuralActuator/train_actuator_diffsim.py
/NeuralActuator/evaluate_actuator.py
/NeuralActuator/requirements.txt
/NeuralActuator/README.md
/NeuralActuator/LICENSE
/NeuralActuator/docs/dataset.md
/NeuralActuator/configs/pick_place.yaml
/NeuralActuator/models/
/NeuralActuator/scripts/*pick_place.sh
/NeuralActuator/robot/
/NeuralActuator/data/weight/pick_place_*/*/*.csv
PATTERNS
    git -C "$upstream" checkout --detach "$pin"
fi
test "$(git -C "$upstream" rev-parse HEAD)" = "$pin"
test "$(find "$upstream/NeuralActuator/data/weight" -name '*.csv' | wc -l)" -eq 50
if [[ ! -e "$weights/omx_pick_place.pkl" ]]; then
    curl -fLsS --retry 2 -o "$weights/omx_pick_place.pkl.part" https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/download/neuralactuator-weights-v1.0/omx_pick_place.pkl
    echo "ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd  $weights/omx_pick_place.pkl.part" | sha256sum -c -
    mv "$weights/omx_pick_place.pkl.part" "$weights/omx_pick_place.pkl"
fi
echo "ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd  $weights/omx_pick_place.pkl" | sha256sum -c -
if [[ ! -e "$venv/bin/python" ]]; then
    /root/miniconda3/bin/python -m venv --system-site-packages "$venv"
fi
export PIP_CACHE_DIR="$root/envs/cache/r1" PIP_DISABLE_PIP_VERSION_CHECK=1
"$venv/bin/python" -m pip install 'jax[cuda12-local]==0.6.2' flax==0.10.7 optax==0.2.5 mujoco==3.3.7 mujoco-mjx==3.3.7 pandas==2.2.3 scipy==1.15.3 scikit-learn==1.6.1 pyyaml==6.0.2 opencv-python-headless==4.12.0.88 matplotlib==3.10.3
if [[ ! -e "$root/envs/r1-causal/bin/python" ]]; then
    /root/miniconda3/bin/python -m venv --system-site-packages "$root/envs/r1-causal"
fi
"$root/envs/r1-causal/bin/python" -m pip install numpy==2.3.2
