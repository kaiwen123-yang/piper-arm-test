"""Execute a run once, recording sampling-based resources and its exit status."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

import psutil
import pynvml as nv


def now():
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    command = args.command[1:] if args.command[0] == "--" else args.command
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    started = time.monotonic()
    receipt = {"argv": command, "cwd": os.getcwd(), "started": now(),
               "status": "running", "exit_code": None, "sample_interval_s": 10}
    target = args.directory / "process.json"
    def save():
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp.replace(target)
    save()
    peak = {}
    with (args.directory / "stdout.log").open("w") as out, (args.directory / "resource.csv").open("w", newline="") as samples:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
        receipt["pid"] = proc.pid
        save()
        root = psutil.Process(proc.pid)
        writer = None
        while proc.poll() is None:
            try:
                children = [root] + root.children(recursive=True)
                pids = {p.pid for p in children}
                rss = 0
                for p in children:
                    try:
                        rss += p.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                graphics = nv.nvmlDeviceGetGraphicsRunningProcesses(handle)
                compute = nv.nvmlDeviceGetComputeRunningProcesses(handle)
                mem = {p.pid: p.usedGpuMemory for p in graphics + compute
                       if p.pid in pids and p.usedGpuMemory is not None}
                device_mem = nv.nvmlDeviceGetMemoryInfo(handle).used
                utilization = nv.nvmlDeviceGetUtilizationRates(handle).gpu
                sample = {"elapsed_s": round(time.monotonic()-started, 3), "processes": len(children),
                          "process_rss_sum_mib": round(rss/2**20, 1), "process_gpu_mib": round(sum(mem.values())/2**20, 1),
                          "gpu_device_mib": round(device_mem/2**20, 1), "gpu_device_util_pct": utilization}
                if writer is None:
                    writer = csv.DictWriter(samples, fieldnames=sample)
                    writer.writeheader()
                writer.writerow(sample)
                samples.flush()
                for k, val in sample.items():
                    if k != "elapsed_s":
                        peak[k] = max(peak.get(k, 0), val)
            except (psutil.NoSuchProcess, nv.NVMLError) as e:
                receipt["last_sampler_warning"] = str(e)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        receipt.update(status="completed" if proc.returncode == 0 else "failed",
                       exit_code=proc.returncode, ended=now(), elapsed_s=time.monotonic()-started,
                       sampled_peaks=peak)
        save()
    nv.nvmlShutdown()
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
