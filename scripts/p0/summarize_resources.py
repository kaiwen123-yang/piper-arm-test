"""Summarize P0 samples and keep shared card usage separate from lane attribution."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.directory.glob("resources*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    rows.sort(key=lambda row: row["utc"])
    if not rows:
        raise ValueError("no project resource samples")
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    result = {
        "start_utc": rows[0]["utc"], "end_utc": rows[-1]["utc"], "samples": len(rows),
        "sample_interval_s": 30, "shared_card_max_mib": max(r["gpu_used_mib_shared"] for r in rows),
        "cgroup_max_anon_gib": max(r["container_anon_bytes"] for r in rows) / 2**30,
        "cgroup_oom_kill_increment": rows[-1]["container_oom_kills"]-rows[0]["container_oom_kills"],
        "min_shared_disk_free_gib": min(r["disk_free_bytes_shared"] for r in rows) / 2**30,
        "lanes": {}, "rss_note":"Sum of resident sizes of matching processes, including shared pages. Compute GPU samples exclude graphics-only Vulkan contexts. A zero can mean a short job fell between samples.",
    }
    for lane in rows[-1]["lanes"]:
        result["lanes"][lane] = {
            "sampled_compute_max_mib":max(r["lanes"][lane]["gpu_compute_mib_sampled"] for r in rows),
            "sampled_rss_sum_max_mib":max(r["lanes"][lane]["rss_kib_sum"] for r in rows) / 1024,
        }
    (output / "resource_summary.json").write_text(json.dumps(result, indent=2)+"\n")
    with (output / "resource_samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        lanes = list(result["lanes"])
        writer.writerow(["utc","shared_gpu_mib","shared_gpu_util_pct","shared_power_w","container_anon_bytes","container_file_bytes",
                         "container_oom_kills","shared_disk_free_bytes",*[f"{k}_gpu_compute_mib" for k in lanes],
                         *[f"{k}_rss_kib_sum" for k in lanes]])
        for r in rows:
            writer.writerow([r["utc"],r["gpu_used_mib_shared"],r["gpu_util_pct_shared"],r["gpu_watts_shared"],
                             r["container_anon_bytes"],r["container_file_cache_bytes"],r["container_oom_kills"],r["disk_free_bytes_shared"],
                             *[r["lanes"][k]["gpu_compute_mib_sampled"] for k in lanes],*[r["lanes"][k]["rss_kib_sum"] for k in lanes]])


if __name__ == "__main__":
    main()
