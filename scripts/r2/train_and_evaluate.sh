#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd -P)
source "$script_dir/environment.sh"
replay_id=${PIPER_R2_REPLAY_ID:-replay-v1}
attempt=${PIPER_R2_ATTEMPT:-official-s1}
[[ "$replay_id" =~ ^[A-Za-z0-9_-]+$ && "$attempt" =~ ^[A-Za-z0-9_-]+$ ]]
data_dir="$PIPER_R2_DATA/$replay_id"
official="$PIPER_R2_RUN/$attempt"
demo="$data_dir/trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5"
run_name=dp_pushcube_nominal_rgb_s1
mkdir -p "$PIPER_R2_RUN" "$PIPER_R2_REPO/data_manifests/r2"
exec 9>"$PIPER_R2_RUN/round01.lock"
flock -n 9 || { echo "Another R2 driver owns the run"; exit 1; }
cd "$PIPER_R2_RUN"
if [[ ! -f "$data_dir/complete.json" ]]; then
    python "$script_dir/run_recorded.py" --directory "$PIPER_R2_RUN/$replay_id-workload" -- \
        python "$script_dir/prepare_demo.py" --source "$PIPER_R2_DATA/motionplanning/trajectory.h5" \
        --work "$data_dir" --manifest "$PIPER_R2_REPO/data_manifests/r2" --workers 2
fi
mkdir -p "$official"
cd "$official"
if [[ ! -f training-complete ]]; then
    test ! -e train-workload || { echo "Existing training workload preserved: $official/train-workload"; exit 1; }
    python - "$PIPER_R2_SRC" <<'PY'
import pathlib,sys,hashlib
src=pathlib.Path(sys.argv[1])/"examples/baselines/diffusion_policy/train_rgbd.py"
assert hashlib.sha256(src.read_bytes()).hexdigest()=="efe90391bfef8eb398f31490d33bc6f77c61c8156198b8a23ed669eac3a5ae12"
text=src.read_text()
old="    evaluate_and_save_best(args.total_iters)\n    log_metrics(args.total_iters)"
assert text.count(old)==1
new=old+'\n    save_ckpt(run_name, "final_after_budget")'
pathlib.Path("train_rgbd_record.py").write_text(text.replace(old,new))
PY
    python "$script_dir/run_recorded.py" --directory "$official/train-workload" -- \
        python "$official/train_rgbd_record.py" --env-id PushCube-v1 --demo-path "$demo" \
        --control-mode pd_ee_delta_pos --sim-backend physx_cpu --num-demos 100 --max_episode_steps 100 \
        --total_iters 30000 --obs-mode rgb --seed 1 --exp-name "$run_name" --demo_type motionplanning \
        --save-freq 5000
    touch training-complete
fi
ckpt="$official/runs/$run_name/checkpoints/best_eval_success_at_end.pt"
if [[ ! -s "$ckpt" ]]; then ckpt="$official/runs/$run_name/checkpoints/final_after_budget.pt"; fi
test -s "$ckpt"
sha256sum "$ckpt" > "$official/selected_checkpoint.sha256"
if [[ ! -f "$PIPER_R2_RUN/formal/summary.json" ]]; then
    python "$script_dir/run_recorded.py" --directory "$official/formal-workload" -- \
        python "$script_dir/formal_eval.py" --config "$PIPER_R2_REPO/configs/r2/nominal.json" \
        --checkpoint "$ckpt" --output "$PIPER_R2_RUN/formal"
fi
