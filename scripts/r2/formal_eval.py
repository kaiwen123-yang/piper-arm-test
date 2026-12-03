"""Frozen seeded PushCube evaluation using the upstream EMA policy and CPU wrappers."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs
from mani_skill.utils.wrappers import CPUGymWrapper, FrameStack
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
import numpy as np
import torch

from train_rgbd import Agent, Args


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make_env(config):
    env = gym.make(
        config["env_id"], robot_uids=config["robot"], obs_mode=config["obs_mode"],
        control_mode=config["control_mode"], reward_mode=config["reward_mode"],
        render_mode="rgb_array", human_render_camera_configs={"shader_pack": "default"},
        sim_backend=config["sim_backend"], max_episode_steps=config["max_episode_steps"],
        reconfiguration_freq=config["reconfiguration_freq"],
    )
    env = FlattenRGBDObservationWrapper(env)
    env = FrameStack(env, num_stack=2)
    return CPUGymWrapper(env, ignore_terminations=True, record_metrics=True)


def record_state(env):
    base = env.unwrapped
    tensors = {
        "qpos": base.agent.robot.get_qpos(), "qvel": base.agent.robot.get_qvel(),
        "cube_pose": base.obj.pose.raw_pose, "tcp_pose": base.agent.tcp.pose.raw_pose,
        "goal_pose": base.goal_region.pose.raw_pose, "cube_linear_velocity": base.obj.linear_velocity,
        "cube_angular_velocity": base.obj.angular_velocity,
    }
    return {name: tensor.detach().cpu().numpy().reshape(-1).copy() for name, tensor in tensors.items()}


def video_frame(env, obs, seed, step, frequency, model_short, success):
    view = np.ascontiguousarray(env.render()[..., :3])
    height, width = view.shape[:2]
    side = 256
    canvas = np.full((height, width + side, 3), 25, dtype=np.uint8)
    canvas[:, :width] = view
    rgb = obs["rgb"][-1, ..., :3]
    canvas[47:47 + side, width:] = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_NEAREST)
    for y, label in [
        (29, "Policy camera"), (335, f"PushCube   seed {seed}"),
        (363, f"Step {step:03d} / 100"), (391, f"Sim time {step / frequency:.2f} s"),
        (419, f"Goal reached: {int(success)}"), (447, "Checkpoint " + model_short),
    ]:
        cv2.putText(canvas, label, (width + 10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (242, 242, 242), 1, cv2.LINE_AA)
    return canvas


def summarize(arrays, seed, frequency):
    cube = arrays["cube_pose"][:, :3]
    goal = arrays["goal_pose"][:, :3]
    tcp = arrays["tcp_pose"][:, :3]
    success = arrays["success"].astype(bool)
    xy_error = np.linalg.norm(cube[:, :2] - goal[:, :2], axis=1)
    motion = np.linalg.norm(cube[:, :2] - cube[0, :2], axis=1)
    final = bool(success[-1])
    once = bool(success[1:].any())
    if final:
        outcome = "terminal_success"
    elif once:
        outcome = "transient_success"
    elif cube[-1, 2] < -0.03 or cube[-1, 2] > 0.08:
        outcome = "cube_left_table"
    elif np.max(motion) < 0.01:
        outcome = "minimal_cube_motion"
    elif cube[-1, 0] < goal[-1, 0] and xy_error[-1] >= 0.1:
        outcome = "short_push"
    else:
        outcome = "missed_target"
    return {
        "seed": seed, "steps": len(arrays["action"]), "control_hz": frequency,
        "success_once": int(once), "success_at_end": int(final),
        "first_success_step": int(np.flatnonzero(success[1:])[0] + 1) if once else None,
        "final_xy_error_m": float(xy_error[-1]), "min_xy_error_m": float(xy_error.min()),
        "max_cube_xy_motion_m": float(motion.max()),
        "min_tcp_cube_distance_m": float(np.linalg.norm(tcp - cube, axis=1).min()),
        "terminal_cube_z_m": float(cube[-1, 2]), "outcome": outcome,
    }


def wilson(successes, size):
    p = successes / size
    z = 1.959963984540054
    den = 1 + z * z / size
    mid = (p + z*z / (2*size)) / den
    half = z * math.sqrt(p*(1-p)/size + z*z/(4*size*size)) / den
    return [max(0.0, mid-half), min(1.0, mid+half)]


def run(config_path, checkpoint, output):
    cfg = json.loads(config_path.read_text())
    protocol = cfg["formal_evaluation"]
    seeds = protocol["seeds"]
    batch_size = protocol["batch_envs"]
    output.mkdir(parents=True, exist_ok=True)
    for kind in ("episodes", "videos", "receipts"):
        (output / kind).mkdir(exist_ok=True)
    model_hash = sha256(checkpoint)
    spec_id = {"model_sha256": model_hash, "protocol_sha256": sha256(config_path),
               "script_sha256": sha256(Path(__file__)), "upstream_sha": cfg["upstream_sha"]}
    identity = output / "identity.json"
    if identity.exists() and json.loads(identity.read_text()) != spec_id:
        raise RuntimeError(f"output directory belongs to another frozen evaluation: {output}")
    identity.write_text(json.dumps(spec_id, indent=2) + "\n")
    device = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    envs = [make_env(protocol) for _ in range(batch_size)]
    shape = SimpleNamespace(single_observation_space=envs[0].observation_space,
                            single_action_space=envs[0].action_space)
    agent = Agent(shape, Args()).to(device)
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["ema_agent"])
    agent.eval()
    frequency = int(envs[0].unwrapped.control_freq)
    horizon = protocol["max_episode_steps"]
    try:
        for start in range(0, len(seeds), batch_size):
            batch = seeds[start:start+batch_size]
            receipt = output / "receipts" / f"batch-{batch[0]}.json"
            if receipt.exists():
                for result in json.loads(receipt.read_text())["episodes"]:
                    for item in ("video", "trajectory"):
                        assert sha256(output / result[item]) == result[item + "_sha256"]
                continue
            since = time.monotonic()
            obs = [env.reset(seed=seed)[0] for env, seed in zip(envs, batch)]
            original = [record_state(env) for env in envs[:len(batch)]]
            series = [{k: [v] for k, v in o.items()} for o in original]
            writers = []
            rng_seed = protocol["policy_rng_seed_base"] + batch[0]
            torch.manual_seed(rng_seed)
            try:
                for j, seed in enumerate(batch):
                    found = bool(envs[j].unwrapped.evaluate()["success"].item())
                    series[j].update(action=[], success=[found], reward=[])
                    writer = imageio.get_writer(output / "videos" / f"seed-{seed}.mp4",
                                                fps=frequency, codec="libx264", quality=7,
                                                macro_block_size=1, ffmpeg_params=["-threads", "1"])
                    writers.append(writer)
                    writer.append_data(video_frame(envs[j], obs[j], seed, 0, frequency, model_hash[:8], found))
                count = 0
                while count < horizon:
                    policy_input = {k: torch.as_tensor(np.stack([o[k] for o in obs]), device=device)
                                    for k in obs[0]}
                    with torch.no_grad():
                        chunk = agent.get_action(policy_input).cpu().numpy()
                    for commands in chunk.transpose(1, 0, 2):
                        count += 1
                        for j, (env, seed) in enumerate(zip(envs, batch)):
                            obs[j], reward, terminated, truncated, info = env.step(commands[j])
                            assert not bool(terminated) and bool(truncated) == (count == horizon)
                            row = series[j]
                            for k, v in record_state(env).items():
                                row[k].append(v)
                            success = bool(info["success"])
                            row["action"].append(commands[j].copy())
                            row["reward"].append(float(reward))
                            row["success"].append(success)
                            writers[j].append_data(video_frame(env, obs[j], seed, count, frequency, model_hash[:8], success))
                        if count == horizon:
                            break
            finally:
                for writer in writers:
                    writer.close()
            results = []
            for j, seed in enumerate(batch):
                arrays = {k: np.stack(v) for k, v in series[j].items()}
                arrays["sim_time_s"] = np.arange(horizon + 1, dtype=np.float64) / frequency
                assert arrays["action"].shape == (100, 4)
                assert all(np.isfinite(v).all() for v in arrays.values())
                row = summarize(arrays, seed, frequency)
                row["trajectory"] = f"episodes/seed-{seed}.npz"
                row["video"] = f"videos/seed-{seed}.mp4"
                np.savez_compressed(output / row["trajectory"], **arrays)
                row["trajectory_sha256"] = sha256(output / row["trajectory"])
                row["video_sha256"] = sha256(output / row["video"])
                results.append(row)
            complete = {"episodes": results, "batch_noise_seed": rng_seed, "wall_s": time.monotonic()-since}
            tmp = receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(complete, indent=2) + "\n")
            tmp.replace(receipt)
            print("completed", batch, "terminal successes", sum(r["success_at_end"] for r in results), flush=True)
    finally:
        for env in envs:
            env.close()
    rows = [row for receipt in sorted((output / "receipts").glob("batch-*.json"))
            for row in json.loads(receipt.read_text())["episodes"]]
    assert [r["seed"] for r in rows] == seeds
    with (output / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"n": len(rows), **spec_id, "control_hz": frequency, "policy_noise_independent_of_test_selection": True}
    for name in ("success_at_end", "success_once"):
        successes = sum(row[name] for row in rows)
        summary[name] = {"count": successes, "fraction": successes / len(rows),
                         "wilson95": wilson(successes, len(rows))}
    summary["median_final_xy_error_m"] = float(np.median([r["final_xy_error_m"] for r in rows]))
    summary["outcomes"] = {k: sum(row["outcome"] == k for row in rows) for k in sorted({r["outcome"] for r in rows})}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.checkpoint, args.output)
