"""Replay a failed training conversion with both native and converted controllers."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np


def outcome(group):
    cube = group["env_states/actors/cube"][:, :3]
    goal = group["env_states/actors/goal_region"][:, :3]
    delta = np.linalg.norm(cube[:, :2] - goal[:, :2], axis=1)
    return {"steps": len(group["actions"]), "cube_xyz_at_reset": cube[0].tolist(),
            "goal_xyz_at_reset": goal[0].tolist(), "cube_xyz_final": cube[-1].tolist(),
            "final_xy_distance_m": float(delta[-1]), "min_xy_distance_m": float(delta.min()),
            "ever_official_success": bool(np.any(group["success"][:])),
            "final_official_success": bool(group["success"][-1])}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    meta = json.loads(args.source.with_suffix(".json").read_text())
    manifest = json.loads(args.manifest.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    failed = set(manifest["failed_source_seeds"])
    results = []
    for ep in meta["episodes"]:
        if ep["episode_seed"] not in failed:
            continue
        seed = ep["episode_seed"]
        row = {"source_episode_id": ep["episode_id"], "source_seed": seed}
        with h5py.File(args.source) as h:
            row["public_recording"] = outcome(h[f"traj_{ep['episode_id']}"])
        for tag, mode in (("native", "pd_joint_pos"), ("converted", "pd_ee_delta_pos")):
            folder = args.out / f"{seed}-{tag}"
            folder.mkdir()
            (folder/"trajectory.h5").symlink_to(args.source.resolve())
            (folder/"trajectory.json").write_text(json.dumps({**meta, "episodes":[ep]}, indent=2))
            cmd = [sys.executable, "-m", "mani_skill.trajectory.replay_trajectory", "--traj-path",
                   str(folder/"trajectory.h5"), "--use-first-env-state", "-o", "rgb",
                   "--allow-failure", "--save-traj", "--save-video", "--num-envs", "1", "-b","physx_cpu"]
            if tag == "converted":
                cmd += ["-c", mode]
            (folder/"argv.json").write_text(json.dumps(cmd, indent=2))
            with (folder/"replay.log").open("w") as f:
                subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
            h5 = folder/f"trajectory.rgb.{mode}.physx_cpu.h5"
            with h5py.File(h5) as h:
                row[tag] = outcome(h["traj_0"])
            videos = list(folder.glob("*.mp4"))
            if len(videos) != 1:
                raise ValueError(f"expected one complete video, got {videos}")
            row[tag]["video"] = str(videos[0].relative_to(args.out))
            row[tag]["video_sha256"] = hashlib.sha256(videos[0].read_bytes()).hexdigest()
            row[tag]["trajectory_sha256"] = hashlib.sha256(h5.read_bytes()).hexdigest()
        results.append(row)
    (args.out/"results.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
