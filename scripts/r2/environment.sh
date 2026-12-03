# Source before running the immutable ManiSkill and Diffusion Policy entry points.
export PIPER_R2_ROOT="${PIPER_R2_ROOT:-/root/autodl-tmp/piper-round01}"
export PIPER_R2_REPO="${PIPER_R2_REPO:-/root/autodl-tmp/piper-arm-test}"
export PIPER_R2_SRC="$PIPER_R2_ROOT/upstream/maniskill"
export PIPER_R2_RUN="$PIPER_R2_ROOT/runs/r2"
export PIPER_R2_DATA="$PIPER_R2_ROOT/data/r2"
export PATH="$PIPER_R2_ROOT/envs/r2/bin:$PATH"
export LD_LIBRARY_PATH="$PIPER_R2_ROOT/envs/r2-runtime/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HOME="$PIPER_R2_ROOT/envs/r2-hf"
export MS_ASSET_DIR="$PIPER_R2_DATA/assets"
export XDG_CACHE_HOME="$PIPER_R2_ROOT/envs/r2-cache"
export PYTHONPATH="$PIPER_R2_SRC:$PIPER_R2_SRC/examples/baselines/diffusion_policy${PYTHONPATH:+:$PYTHONPATH}"
