"""Repeat the original two-worker source prefix and retain every converted outcome."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import h5py
import imageio.v2 as imageio
import numpy as np

from inspect_conversion_failure import outcome


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.source.resolve()
    meta = json.loads(source.with_suffix(".json").read_text())
    previous = set(json.loads(args.manifest.read_text())["failed_source_seeds"])
    (args.out/"trajectory.h5").symlink_to(source)
    (args.out/"trajectory.json").write_text(json.dumps({**meta, "episodes":meta["episodes"][:100]}))
    cmd = [sys.executable, "-m", "mani_skill.trajectory.replay_trajectory", "--traj-path",
           str(args.out/"trajectory.h5"), "--use-first-env-state", "-c", "pd_ee_delta_pos", "-o", "rgb",
           "--allow-failure", "--save-traj", "--count", "100", "--num-envs", "2", "-b","physx_cpu"]
    (args.out/"argv.json").write_text(json.dumps(cmd,indent=2)+"\n")
    with (args.out/"replay.log").open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    path = args.out/"trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5"
    converted = json.loads(path.with_suffix(".json").read_text())
    rows = []
    with h5py.File(path) as h:
        for ep in converted["episodes"]:
            group = h[f"traj_{ep['episode_id']}"]
            seed = ep["episode_seed"]
            r = {"seed": seed, "dropped_in_original_conversion":seed in previous, **outcome(group)}
            if not r["final_official_success"] or seed in previous:
                # Use actual directly recorded RGB from this run, with reset and terminal frames.
                frames = group["obs/sensor_data/base_camera/rgb"][:]
                assert len(frames) == r["steps"]+1
                with imageio.get_writer(args.out/f"seed-{seed}.mp4", fps=20, codec="libx264",quality=8) as movie:
                    for frame in frames:
                        movie.append_data(frame)
                np.savez_compressed(args.out/f"seed-{seed}.npz", action=group["actions"][:],
                    cube=group["env_states/actors/cube"][:], goal=group["env_states/actors/goal_region"][:],
                    qpos=group["obs/agent/qpos"][:], qvel=group["obs/agent/qvel"][:],
                    success=group["success"][:], tcp_pose=group["obs/extra/tcp_pose"][:])
            rows.append(r)
    assert len(rows) == 100
    (args.out/"results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print([(r["seed"],r["final_official_success"],r["final_xy_distance_m"]) for r in rows
           if r["dropped_in_original_conversion"] or not r["final_official_success"]], flush=True)


if __name__ == "__main__":
    main()
