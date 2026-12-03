#!/usr/bin/env bash
# Receipts are written atomically by the formal policy evaluator.
set -euo pipefail
p=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
dir=$(cd "$(dirname "$0")" && pwd -P)
r2="$p/runs/r2"
e1_root="$p/runs/e1"
mkdir -p "$e1_root"
exec 8>"$e1_root/gate.lock"
flock -n 8 || { echo "E1 gate is already being watched"; exit 3; }
selection="$r2/official-s1/selected_checkpoint.sha256"
while true; do
    if [[ -s "$selection" && -f "$r2/formal/receipts/batch-57015.json" ]]; then
        if "$p/envs/r2/bin/python" - "$r2/formal/receipts" <<'PY'
import json,sys
from pathlib import Path
rows=[r for p in Path(sys.argv[1]).glob("batch-*.json")
        for r in json.loads(p.read_text())["episodes"]]
good=set(range(57000,57020)) <= {r["seed"] for r in rows} and any(r["success_at_end"] for r in rows)
sys.exit(0 if good else 1)
PY
        then break; fi
    fi
    if [[ -s "$r2/formal/summary.json" ]]; then
        echo "R2 formal evaluation closed without a qualifying entry witness"
        exit 2
    fi
    sleep 15
done
read -r digest checkpoint < "$selection"
echo "$(date -Is) R2 checkpoint $digest"
bash "$dir/run.sh" "$r2/formal/episodes" "$checkpoint" "$e1_root/paired-v1" "${1:-2}"
"$p/envs/r2/bin/python" "$dir/package.py" "$e1_root/paired-v1" "$e1_root/assets" "$e1_root/public"
