"""Summarize terminal outcomes and directional errors using only recorded rollouts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def describe(rows):
    keys = ["terminal_xy_m", "goal_minus_cube_x_m", "abs_goal_minus_cube_y_m",
            "max_forward_progress_m", "max_xy_motion_m", "min_tcp_to_cube_center_m"]
    return {"n": len(rows), "median": {k: float(np.median([r[k] for r in rows])) for k in keys}
            if rows else None}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--formal", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with (args.formal / "episodes.csv").open() as src:
        episodes = list(csv.DictReader(src))
    rows = []
    for ep in episodes:
        with np.load(args.formal / ep["trajectory"]) as data:
            cube = data["cube_pose"][:,:3]
            goal = data["goal_pose"][:,:3]
            tcp = data["tcp_pose"][:,:3]
            rows.append({"seed": int(ep["seed"]), "outcome": ep["outcome"],
                         "terminal_success": bool(int(ep["success_at_end"])),
                         "terminal_xy_m": float(np.linalg.norm(cube[-1,:2]-goal[-1,:2])),
                         "goal_minus_cube_x_m": float(goal[-1,0]-cube[-1,0]),
                         "abs_goal_minus_cube_y_m": float(np.abs(goal[-1,1]-cube[-1,1])),
                         "ever_crossed_near_x_edge": bool(np.any(cube[:,0] >= goal[:,0]-0.1)),
                         "max_forward_progress_m": float((cube[:,0]-cube[0,0]).max()),
                         "max_xy_motion_m": float(np.linalg.norm(cube[:,:2]-cube[0,:2],axis=1).max()),
                         "min_tcp_to_cube_center_m": float(np.linalg.norm(tcp-cube,axis=1).min())})
    failed = [r for r in rows if not r["terminal_success"]]
    summary = {"description": "Post hoc geometry readout from the frozen episodes. The target radius is 0.1 m.",
               "all": describe(rows), "terminal_success": describe([r for r in rows if r["terminal_success"]]),
               "terminal_failure": describe(failed), "by_preregistered_outcome": {
                   k:describe([r for r in rows if r["outcome"] == k]) for k in sorted({r["outcome"] for r in rows})},
               "failures_not_reaching_near_x_edge": sum(not r["ever_crossed_near_x_edge"] for r in failed),
               "failures_final_forward_shortfall_at_least_radius": sum(r["goal_minus_cube_x_m"] >= 0.1 for r in failed),
               "failures_final_lateral_error_at_least_radius": sum(r["abs_goal_minus_cube_y_m"] >= 0.1 for r in failed),
               "minimum_validity": "TCP-to-center distance and cube mobility describe motion. Contact forces are not recorded."}
    args.out.write_text(json.dumps(summary,indent=2) + "\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
