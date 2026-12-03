#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
pip="$base/envs/r3/bin/pip"
# The experiment uses the TF Graphics rotation transform only. A CPU TensorFlow avoids a second CUDA runtime.
"$pip" install --no-deps tensorflow-cpu==2.19.0 tensorflow-datasets==4.9.9 tensorflow-graphics==2021.12.3
"$pip" install 'numpy>=1.26,<2.2' 'protobuf>=5.26,<6' absl-py astunparse flatbuffers gast google-pasta \
  libclang termcolor opt-einsum keras==3.10.0 tensorboard==2.19.0 'ml-dtypes>=0.5.1,<0.6' \
  wrapt grpcio tensorflow-io-gcs-filesystem etils array-record dm-tree immutabledict simple_parsing \
  tensorflow-metadata==1.16.1 promise einops pyarrow trimesh toml
"$base/envs/r3/bin/python" -m pip freeze > "$base/runs/r3/pip-freeze-research.txt"
