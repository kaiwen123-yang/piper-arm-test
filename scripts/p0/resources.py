"""Sample the shared container and aggregate only this project's processes.

NVML's compute-process list excludes graphics-only contexts. The card-wide
measurement captures them but includes other projects. RSS sums shared pages.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


CGROUP = Path("/sys/fs/cgroup")
LANES = ("r1", "r2", "r3", "e1")


def stats(path):
    return {key: int(value) for key, value in
            (line.split() for line in path.read_text().splitlines())}


def gpu_query(kind, fields):
    command = ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def processes(project, repo):
    lanes = {}
    rss = defaultdict(int)
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            cwd = os.readlink(entry / "cwd")
            exe = os.readlink(entry / "exe")
            context = " ".join((cwd, exe, cmd))
            if str(project) not in context and str(repo) not in context:
                continue
            # E1 shares the R2 interpreter and reads the R2 episode bank.
            # Attribute a script by its own path before considering input paths.
            lane = next((key for key in LANES if f"/scripts/{key}/" in cmd), None)
            if lane is None:
                markers = {"r1": "/upstream/neuralactuator/", "r2": "/upstream/maniskill/",
                           "r3": "/upstream/droid_", "e1": "/runs/e1/"}
                lane = next((key for key in LANES if any(token in context for token in
                             (f"/runs/{key}/", f"/envs/{key}/", f"/data/{key}/", markers[key]))), None)
            if lane is None:
                continue
            status = (entry / "status").read_text()
            resident = next((int(line.split()[1]) for line in status.splitlines()
                             if line.startswith("VmRSS:")), 0)
            rss[lane] += resident
            lanes[int(entry.name)] = lane
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return lanes, rss


def sample(project, repo):
    card, = gpu_query("gpu", "memory.used,utilization.gpu,power.draw")
    cgroup = stats(CGROUP / "memory.stat")
    by_pid, rss = processes(project, repo)
    gpu_mem = defaultdict(int)
    for fields in gpu_query("compute-apps", "pid,used_gpu_memory"):
        if len(fields) == 2 and fields[0].isdigit() and fields[1].isdigit():
            lane = by_pid.get(int(fields[0]))
            if lane is not None:
                gpu_mem[lane] += int(fields[1])
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_used_mib_shared": int(card[0]),
        "gpu_util_pct_shared": int(card[1]),
        "gpu_watts_shared": float(card[2]),
        "container_anon_bytes": cgroup["anon"],
        "container_file_cache_bytes": cgroup["file"],
        "container_oom_kills": stats(CGROUP / "memory.events")["oom_kill"],
        "disk_free_bytes_shared": shutil.disk_usage(project).free,
        "lanes": {key: {"rss_kib_sum": rss[key], "gpu_compute_mib_sampled": gpu_mem[key]}
                  for key in LANES}
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--project", type=Path, default=Path("/root/autodl-tmp/piper-round01"))
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    stop_file = args.output.with_suffix(".stop")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", buffering=1) as stream:
        while not stop_file.exists():
            record = sample(args.project, repo)
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
