"""Compare the actual held-out reset states to the 100 demonstrations the trainer read."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    argv = json.loads((args.official / "train-workload/process.json").read_text())["argv"]
    demo = Path(argv[argv.index("--demo-path")+1])
    count = int(argv[argv.index("--num-demos")+1])
    metadata = json.loads(demo.with_suffix(".json").read_text())["episodes"][:count]
    with h5py.File(demo) as file:
        xy = np.stack([file[f"traj_{r['episode_id']}/env_states/actors/cube"][0,:2] for r in metadata])
        qpos = np.stack([file[f"traj_{r['episode_id']}/obs/agent/qpos"][0] for r in metadata])
    rows = []
    test_xy = []
    test_qpos = []
    for path in sorted((args.formal / "episodes").glob("seed-*.npz")):
        seed = int(path.stem.split("-")[-1])
        with np.load(path) as case:
            observed_xy = case["cube_pose"][0,:2]
            observed_qpos = case["qpos"][0]
            test_xy.append(observed_xy)
            test_qpos.append(observed_qpos)
            dx = np.linalg.norm(xy-observed_xy, axis=1)
            dq = np.abs(qpos-observed_qpos)
        nearest_xy = int(np.argmin(dx))
        rows.append({
            "seed": seed,
            "same_source_seed": int(seed in {int(r["episode_seed"]) for r in metadata}),
            "nearest_xy_source_seed": metadata[nearest_xy]["episode_seed"],
            "nearest_xy_distance_m": float(dx.min()),
            "max_arm_rad_error_at_nearest_xy": float(dq[nearest_xy,:7].max()),
            "max_gripper_m_error_at_nearest_xy": float(dq[nearest_xy,7:].max()),
            "matches_at_1e_minus_5_m_and_rad": int(np.sum(
                (dx <= 1e-5) & (dq[:,:7].max(axis=1) <= 1e-5) & (dq[:,7:].max(axis=1) <= 1e-5)))
        })
    assert len(rows) == 100
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    nearest = [r["nearest_xy_distance_m"] for r in rows]
    summary = {"train_episodes": count, "formal_episodes": len(rows),
               "distinct_formal_qpos": len(np.unique(test_qpos, axis=0)),
               "distinct_formal_cube_xy": len(np.unique(test_xy, axis=0)),
               "shared_integer_seeds": sum(r["same_source_seed"] for r in rows),
               "cross_split_pose_matches": sum(r["matches_at_1e_minus_5_m_and_rad"] for r in rows),
               "minimum_of_nearest_xy_m": float(min(nearest)),
               "median_of_nearest_xy_m": float(np.median(nearest))}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
