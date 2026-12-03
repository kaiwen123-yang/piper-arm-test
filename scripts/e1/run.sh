#!/usr/bin/env bash
# Run in a named tmux only after the frozen R2 evaluation is available.
set -euo pipefail
episodes=${1:?R2 directory with complete seed-*.npz episodes}
checkpoint=${2:?exact R2 checkpoint used by those episodes}
out=${3:?E1 output directory}
workers=${4:-1}
case "$workers" in 1|2|3|4) ;; *) echo "workers must be 1..4" >&2; exit 2;; esac
p=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
here=$(cd "$(dirname "$0")" && pwd)
py="$p/envs/r2/bin/python"
export PIPER_R2_ROOT="$p"
source "$here/../r2/environment.sh"
mkdir -p "$out"
exec 9>"$out/batch.lock"
flock -n 9 || { echo "An E1 batch already owns this directory"; exit 3; }
digest=$(sha256sum "$checkpoint" | cut -d' ' -f1)
"$py" - "$episodes" "$out" "$digest" <<'PY'
import sys, hashlib, json, os
from pathlib import Path
import numpy as np
bank, target, digest = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
identity = json.loads((bank.parent / "identity.json").read_text())
if identity["model_sha256"] != digest:
    raise SystemExit("checkpoint does not match the recorded R2 formal policy")
records = {}
for receipt in sorted((bank.parent / "receipts").glob("batch-*.json")):
    for row in json.loads(receipt.read_text())["episodes"]:
        records[row["seed"]] = row
if not set(range(57000,57020)).issubset(records):
    raise SystemExit("First 20 formal episodes are not committed in batch receipts")
manifest, successful = [], []
for seed, recorded in sorted(records.items()):
    path = bank / f"seed-{seed}.npz"
    end = bool(recorded["success_at_end"])
    if seed < 57020:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != recorded["trajectory_sha256"]:
            raise ValueError(f"R2 trajectory digest mismatch: {seed}")
        with np.load(path, allow_pickle=False) as d:
            if d["action"].shape != (100,4) or d["cube_pose"].shape != (101,7):
                raise ValueError(f"incomplete trajectory {seed}")
            assert end == bool(d["success"][-1].item())
        manifest.append(dict(seed=seed, success_at_end=end, sha256=sha))
    if end:
        successful.append(seed)
if not successful:
    raise SystemExit("R2 formal bank has no successful complete episodes; E1 not eligible")
evidence = dict(r2_checkpoint_sha256=digest, episodes=manifest)
print("E1 nominal entry witness:", successful[0], flush=True)
path = target / "source_bank.json"
if path.exists() and json.loads(path.read_text()) != evidence:
    raise SystemExit("source bank changed; use separate directory")
temp = path.with_suffix(".tmp")
temp.write_text(json.dumps(evidence, indent=2)+"\n")
os.replace(temp,path)
PY
pids=()
for ((worker=0; worker<workers; worker++)); do
    selected=()
    for ((seed=57000+worker; seed<57020; seed+=workers)); do selected+=(--seed "$seed"); done
    nice -n 8 "$py" -u "$here/paired_push.py" --episodes "$episodes" --checkpoint-sha256 "$digest" \
        --out "$out/cases" "${selected[@]}" > "$out/worker-${worker}-$(date +%s%N).txt" 2>&1 &
    pids+=("$!")
done
result=0
for pid in "${pids[@]}"; do wait "$pid" || result=$?; done
(( result == 0 )) || exit "$result"
"$py" "$here/analyze.py" "$out/cases" "$out/analysis"
