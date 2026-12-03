#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
v="$base/envs/r3-native"
/root/miniconda3/bin/python -m venv --system-site-packages "$v"
"$v/bin/pip" install --disable-pip-version-check 'huggingface-hub==0.25.2' diffusers==0.11.1 transformers==4.46.3 h5py==3.12.1 opencv-python-headless==4.11.0.86 'safetensors==0.5.3' 'termcolor==2.5.0' 'tensorboardX==2.6.2.2' 'einops==0.8.1' 'imageio==2.37.0' 'imageio-ffmpeg==0.6.0' 'wandb==0.19.11'
"$v/bin/pip" install --disable-pip-version-check scipy==1.17.1
"$v/bin/python" -m pip freeze > "$base/runs/r3/pip-freeze-native.txt"
