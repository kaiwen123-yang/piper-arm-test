"""Convert a prefix of the fixed motion-planning release with upstream replay."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from mani_skill.trajectory.merge_trajectory import merge_trajectories


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def content_stats(group):
    """Hash canonical arrays in path order. RGB is streamed in small chunks."""
    h = hashlib.sha256()
    missing = 0
    schema = {}
    def visit(name, field):
        nonlocal missing
        if not isinstance(field, h5py.Dataset):
            return
        n = len(field) if field.ndim else 1
        schema[name] = {"dtype": str(field.dtype), "shape_after_time": list(field.shape[1:])}
        h.update((name + "\0" + str(field.dtype) + "\0" + str(field.shape) + "\0").encode())
        for index in range(0, n, 16):
            arr = np.ascontiguousarray(field[index:index+16] if field.ndim else field[()])
            if arr.dtype.kind in "fc":
                missing += int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
            h.update(arr.tobytes())
    group.visititems(visit)
    return h.hexdigest(), missing, schema


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def source_manifest(h5_path, info):
    episodes = []
    with h5py.File(h5_path) as h5:
        assert len(h5) == len(info["episodes"])
        for ep in info["episodes"]:
            group = h5[f"traj_{ep['episode_id']}"]
            fingerprint, nonfinite, schema = content_stats(group)
            actions = group["actions"]
            assert actions.shape == (ep["elapsed_steps"], 8)
            episodes.append({"id": ep["episode_id"], "seed": ep["episode_seed"],
                             "steps": len(actions), "success": ep["success"],
                             "sha256_arrays": fingerprint, "nonfinite": nonfinite})
    return {"file_sha256": digest(h5_path), "json_sha256": digest(h5_path.with_suffix(".json")),
            "source_revision": "d674485bbffdd533914e52d272fdda34c0515608",
            "source_url": "https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/tree/"
                          "d674485bbffdd533914e52d272fdda34c0515608/demos/PushCube-v1/motionplanning",
            "source_kind": "public_sim_demo", "declared_dataset_license": "Apache-2.0",
            "producer_commit": info.get("commit_info"), "env": info["env_info"], "fields": schema,
            "coordinate_contract": "Panda pd_joint_pos: seven absolute joint targets, gripper scalar. "
                                   "No physical units inferred for the raw gripper input.",
            "clock": "Simulation control-step index, no hardware capture/receive timestamps.",
            "unique_episode_hashes": len(set(e["sha256_arrays"] for e in episodes)), "episodes": episodes}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.manifest.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    raw = args.source.resolve()
    info = json.loads(raw.with_suffix(".json").read_text())
    parsed = source_manifest(raw, info)
    assert parsed["file_sha256"] == "d74a4c0efdbf68cb5512dabfc9dfa2759fb53c7f221b15ded92b0d03533f3f2b"
    write_json(args.manifest / "motionplanning_raw.json", parsed)
    filename = "trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5"
    final = args.work / filename
    if (args.work / "complete.json").exists():
        assert digest(final) == json.loads((args.work / "complete.json").read_text())["converted_sha256"]
        return
    selected = []
    shard_paths = []
    attempted = []
    cursor = 0
    while len(selected) < 100 and cursor < len(info["episodes"]):
        count = 100 if cursor == 0 else min(max(8, 100-len(selected)), len(info["episodes"])-cursor)
        episodes = info["episodes"][cursor:cursor+count]
        folder = args.work / f"source-{cursor:04d}-{cursor+len(episodes)-1:04d}"
        marker = folder / "complete.json"
        if not marker.exists():
            if folder.exists():
                raise RuntimeError(f"unfinished replay shard preserved at {folder}; diagnose then use a new --work")
            folder.mkdir()
            (folder / "trajectory.h5").symlink_to(raw)
            write_json(folder / "trajectory.json", {**info, "episodes": episodes})
            command = [sys.executable, "-m", "mani_skill.trajectory.replay_trajectory",
                       "--traj-path", str(folder / "trajectory.h5"), "--use-first-env-state",
                       "-c", "pd_ee_delta_pos", "-o", "rgb", "--save-traj",
                       "--count", str(len(episodes)), "--num-envs", str(args.workers), "-b", "physx_cpu"]
            write_json(folder / "command.json", {"argv": command, "cwd": os.getcwd(),
                       "started": dt.datetime.now().astimezone().isoformat()})
            with (folder / "replay.log").open("w") as out:
                subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
            write_json(marker, {"sha256": digest(folder / filename)})
        h5 = folder / filename
        assert digest(h5) == json.loads(marker.read_text())["sha256"]
        kept = [e["episode_seed"] for e in json.loads(h5.with_suffix(".json").read_text())["episodes"]]
        assert len(kept) == len(set(kept))
        requested = [e["episode_seed"] for e in episodes]
        assert kept == [i for i in requested if i in set(kept)], (kept, requested)
        attempted.extend(requested)
        selected.extend(kept)
        shard_paths.append(h5)
        cursor += len(episodes)
    if len(selected) < 100:
        raise RuntimeError(f"only {len(selected)} successful conversions after {cursor} raw attempts")
    if len(shard_paths) == 1:
        final.symlink_to(shard_paths[0])
        final.with_suffix(".json").symlink_to(shard_paths[0].with_suffix(".json"))
    else:
        merge_trajectories(str(final), [str(path) for path in shard_paths])
    with h5py.File(final) as dataset:
        info_converted = json.loads(final.with_suffix(".json").read_text())
        rows = []
        for index, ep in enumerate(info_converted["episodes"]):
            traj = dataset[f"traj_{ep['episode_id']}"]
            assert ep["episode_seed"] == selected[index]
            fingerprint, nonfinite, schema = content_stats(traj)
            steps, dims = traj["actions"].shape
            assert dims == 4 and steps == ep["elapsed_steps"] and nonfinite == 0
            assert traj["obs/sensor_data/base_camera/rgb"].shape == (steps+1, 128, 128, 3)
            rows.append({"replay_id": ep["episode_id"], "source_seed": selected[index], "control_steps": steps,
                         "sha256_arrays": fingerprint, "nonfinite": nonfinite,
                         "split": "train" if index < 100 else "converted_unused"})
        assert len({r["sha256_arrays"] for r in rows[:100]}) == 100
    manifest = {"source_kind": "replayed_render", "train_demo_count": 100,
                "source": parsed["source_url"], "upstream_sha": "62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3",
                "source_file_sha256": parsed["file_sha256"], "converted_sha256": digest(final),
                "converted_json_sha256": digest(final.with_suffix(".json")), "env": info_converted["env_info"],
                "schema": schema, "attempted_source_seeds": attempted,
                "failed_source_seeds": sorted(set(attempted)-set(selected)), "episodes": rows,
                "actions": "Controller-normalized [dx,dy,dz,gripper], Panda pd_ee_delta_pos. "
                           "XYZ command bounds [-0.1,0.1] m before IK; see locked Panda controller for frame.",
                "time": "obs[k] is available for action[k]; obs[k+1] follows env.step(action[k]). "
                        "Step clock is simulated. RGB uint8. Upstream scales /255 and uses raw state. "
                        "No validation-data normalization.", "split_policy":
                        "First 100 kept demonstrations, independent formal evaluation via seeds 57000..57099. "
                        "Upstream online periodic evaluation selects the checkpoint."}
    write_json(args.manifest / "rgb_replay.json", manifest)
    write_json(args.work / "complete.json", manifest)
    print(f"retained {len(selected)} / {cursor}, training uses first 100", flush=True)


if __name__ == "__main__":
    main()
