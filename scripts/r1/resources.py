"""Run the child to its natural exit; record process-tree resources on Linux."""
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def descendants(pid):
    current = [pid]
    found = {pid}
    while current:
        parent = current.pop()
        for thread in Path(f"/proc/{parent}/task").glob("*/children"):
            try:
                children = set(map(int,thread.read_text().split()))
            except (FileNotFoundError, ProcessLookupError):
                continue
            current.extend(children-found)
            found |= children
    return found


def sample(pid, out, stop, samples):
    with out.with_name("resource_samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s","reported_compute_mib_for_process_tree","device_used_mib_shared","device_util_percent_shared"])
        start = time.monotonic()
        while True:
            try:
                pids = descendants(pid)
                details = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True)
                mib = sum(int(memory.strip()) for line in details.splitlines() for job,memory in [line.split(",")] if int(job) in pids and memory.strip().isdigit())
                status = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines()[0]
                used, util = [int(s.strip()) for s in status.split(",")]
                writer.writerow([round(time.monotonic()-start,2),mib,used,util])
                stream.flush()
                samples.append(mib)
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
                print(f"resource sample unavailable: {exc}",file=sys.stderr,flush=True)
            if stop.wait(5):
                return


def main():
    out = Path(sys.argv[1])
    started = time.monotonic()
    proc = subprocess.Popen(sys.argv[2:])
    event = threading.Event()
    samples = []
    thread = threading.Thread(target=sample,args=(proc.pid,out,event,samples),daemon=True)
    thread.start()
    _, status, usage = os.wait4(proc.pid,0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    event.set()
    thread.join()
    stats = dict(exit_code=proc.returncode,elapsed_s=time.monotonic()-started,max_rss_kib=usage.ru_maxrss,
                 user_cpu_s=usage.ru_utime,system_cpu_s=usage.ru_stime,
                 sampled_peak_process_gpu_mib=max(samples) if samples else None,interval_s=5)
    out.write_text(json.dumps(stats,indent=2)+"\n")
    sys.exit(proc.returncode if proc.returncode>=0 else 128-proc.returncode)


if __name__ == "__main__":
    main()
