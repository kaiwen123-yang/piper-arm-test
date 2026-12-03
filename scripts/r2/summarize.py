"""Export source scalars, case results, videos and falsifiable plots for the frozen run."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--formal", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    training = args.official / "runs" / "dp_pushcube_nominal_rgb_s1"
    acc = EventAccumulator(str(training), size_guidance={"scalars": 0})
    acc.Reload()
    all_scalars = [{"tag": name, "iteration_label": event.step, "value": event.value, "wall_unix_s": event.wall_time}
                   for name in sorted(acc.Tags()["scalars"]) for event in acc.Scalars(name)]
    write_csv(args.output / "training_scalars.csv", all_scalars)
    summary = json.loads((args.formal / "summary.json").read_text())
    with (args.formal / "episodes.csv").open() as f:
        episodes = list(csv.DictReader(f))
    ordered_seeds = [int(row["seed"]) for row in episodes]
    assert ordered_seeds == list(range(57000, 57100))
    formal_public = args.output / "formal"
    formal_public.mkdir(exist_ok=True)
    for fn in ("identity.json", "summary.json", "episodes.csv"):
        shutil.copyfile(args.formal / fn, formal_public / fn)
    selected = {}
    for row in episodes:
        selected.setdefault("first_overall", row)
        selected.setdefault(row["outcome"], row)
    selected_paths = {}
    for name, row in selected.items():
        src = args.formal / row["video"]
        dest = formal_public / src.name
        if not dest.exists():
            shutil.copyfile(src, dest)
        assert file_hash(dest) == row["video_sha256"]
        selected_paths[name] = {"seed": int(row["seed"]), "file": dest.name,
                                "sha256": row["video_sha256"], "outcome": row["outcome"]}
    (formal_public / "representative_videos.json").write_text(json.dumps(selected_paths, indent=2)+"\n")
    with gzip.open(formal_public / "step_metrics.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "step", "sim_time_s", "success", "cube_x", "cube_y", "cube_z",
                         "target_x", "target_y", "tcp_x", "tcp_y", "tcp_z", "dx", "dy", "dz", "gripper"])
        for row in episodes:
            path = args.formal / row["trajectory"]
            assert file_hash(path) == row["trajectory_sha256"]
            with np.load(path) as data:
                assert data["action"].shape == (100,4) and len(data["cube_pose"]) == 101
                for i in range(101):
                    cmd = data["action"][i] if i < 100 else [None]*4
                    writer.writerow([row["seed"], i, data["sim_time_s"][i], int(data["success"][i]),
                                   *data["cube_pose"][i,:3], *data["goal_pose"][i,:2], *data["tcp_pose"][i,:3], *cmd])
            vpath = args.formal / row["video"]
            assert file_hash(vpath) == row["video_sha256"]
            info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames,width,height", "-of", "json", str(vpath)])
            video = json.loads(info)["streams"][0]
            assert int(video["nb_frames"]) == 101 and int(video["width"]) >= 512
    checkpoints = [{"file": f.name, "bytes": f.stat().st_size, "sha256": file_hash(f)}
                   for f in sorted((training / "checkpoints").glob("*.pt"))]
    (args.output / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2) + "\n")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.0), layout="constrained")
    loss = acc.Scalars("losses/total_loss")
    axes[0].plot([x.step/1000 for x in loss], [x.value for x in loss], color="#35628c", lw=1.8)
    axes[0].set(xlabel="Iteration label (thousands)", ylabel="Sampled noise MSE", title="Training")
    for name, label, color, marker in [("success_at_end", "At step 100", "#236899", "o"),
                                        ("success_once", "Ever reached", "#aa5525", "x")]:
        ev = acc.Scalars(f"eval/{name}")
        axes[1].plot([x.step/1000 for x in ev], [x.value for x in ev], marker=marker, color=color,
                     lw=1.4, label=label, alpha=0.9)
    axes[1].set(xlabel="Iteration label (thousands)", ylabel="Fraction of episodes", ylim=(-0.03,1.03),
                title="Training-time selection")
    axes[1].legend(frameon=False, fontsize=8)
    errors = np.sort([float(row["final_xy_error_m"])*100 for row in episodes])
    axes[2].step(errors, np.arange(1,len(errors)+1)/len(errors), where="post", color="#24735a", lw=1.8)
    axes[2].axvline(10, ls="--", lw=1, color="#666666", label="10 cm XY radius")
    axes[2].set(xlabel="Final XY error (cm)", ylabel="Empirical cumulative fraction", ylim=(0,1.03),
                title="100 independent resets")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", color="#d8dde0", lw=0.6)
        ax.set_axisbelow(True)
        ax.title.set_weight("semibold")
    fig.savefig(args.output / "nominal_results.png", dpi=210)
    fig.savefig(args.output / "nominal_results.svg")
    plt.close(fig)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
