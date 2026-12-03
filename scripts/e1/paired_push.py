"""Matched, naturally stepped PushCube experiments using frozen R2 action logs."""
import argparse
import fcntl
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import sapien
import torch
from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils.registration import register_env
from transforms3d.euler import euler2quat


CONFIG = Path(__file__).resolve().parents[2] / "configs/e1/paired_pushcube.json"


@register_env("PiperResearchPairedPush-v1", max_episode_steps=100)
class WristInstrumentedPush(PushCubeEnv):
    @property
    def _default_sensor_configs(self):
        # Both transforms are from the fixed panda_v3.urdf. No extra rigid body.
        hand_to_base = sapien.Pose([0.035, 0, 0.036], euler2quat(0, -1.5707, 3.1415))
        base_to_camera = sapien.Pose([0, 0.02, 0.0115])
        camera = CameraConfig(
            "wrist_camera", hand_to_base * base_to_camera,
            width=128, height=128, fov=np.pi / 2, near=0.01, far=100,
            mount=self.agent.robot.links_map["panda_hand"],
        )
        return [*super()._default_sensor_configs, camera]


def vector(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value).reshape(-1).copy()


def read_properties(env):
    cube = env.obj._bodies[0]
    material = cube.collision_shapes[0].physical_material
    joints = [joint._objs[0] for joint in env.agent.controller.controllers["arm"].joints]
    def contacts_on(body):
        materials = [shape.physical_material for shape in body.collision_shapes]
        return [[float(m.static_friction), float(m.dynamic_friction), float(m.restitution)]
                for m in materials]
    return {
        "mass": float(cube.mass),
        "inertia": list(map(float, cube.inertia)),
        "friction": [float(material.static_friction), float(material.dynamic_friction)],
        "restitution": float(material.restitution),
        "stiffness": [float(j.stiffness) for j in joints],
        "damping": [float(j.damping) for j in joints],
        "force_limits": [float(j.force_limit) for j in joints],
        "table_contact_materials": contacts_on(env.table_scene.table._bodies[0]),
        "left_finger_contact_materials": contacts_on(env.agent.robot.links_map["panda_leftfinger"]._bodies[0]),
        "right_finger_contact_materials": contacts_on(env.agent.robot.links_map["panda_rightfinger"]._bodies[0]),
    }


def apply_condition(env, factor, scale):
    original = read_properties(env)
    cube = env.obj._bodies[0]
    if factor == "mass":
        cube.mass = original["mass"] * scale
        cube.inertia = np.asarray(original["inertia"]) * scale
    elif factor == "friction":
        # Replace only the cube's material; do not mutate the default shared material.
        shape = cube.collision_shapes[0]
        static, dynamic = original["friction"]
        new_material = sapien.physx.PhysxMaterial(
            static * scale, dynamic * scale, original["restitution"]
        )
        shape.physical_material = new_material
    elif factor in ("stiffness", "damping"):
        arm = env.agent.controller.controllers["arm"]
        for idx, joint in enumerate(arm.joints):
            k = original["stiffness"][idx] * (scale if factor == "stiffness" else 1)
            d = original["damping"][idx] * (scale if factor == "damping" else 1)
            mode = arm.config.drive_mode
            joint.set_drive_properties(
                k, d, force_limit=original["force_limits"][idx],
                mode=mode if isinstance(mode, str) else mode[idx]
            )
    elif factor != "none":
        raise ValueError(f"unknown factor {factor}")
    actual = read_properties(env)
    for key, before in original.items():
        multiplier = scale if key == factor or (factor == "mass" and key == "inertia") else 1.0
        np.testing.assert_allclose(actual[key], np.asarray(before) * multiplier, rtol=2e-5, atol=1e-10)
    return original, actual


def blue_features(rgb):
    # Color-only observation, computed before the human-readable video overlay.
    red, green, blue = rgb.astype(np.int32).transpose(2, 0, 1)
    mask = (blue > 38) & (blue > 1.25 * green + 6) & (blue > 1.4 * red + 6)
    rows, cols = np.nonzero(mask)
    centroid = [cols.mean() / 127, rows.mean() / 127] if len(rows) else [-1.0, -1.0]
    occupancy = mask.reshape(4, 32, 4, 32).mean(axis=(1, 3)).ravel()
    return np.asarray([mask.mean(), *centroid, *occupancy], dtype=np.float32), mask


def observe(env, obs):
    robot = env.agent.robot
    wrist = obs["sensor_data"]["wrist_camera"]["rgb"][0].cpu().numpy()
    outside = obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()
    features, detected = blue_features(wrist)
    # Audit the RGB proxy with privileged labels. These are never read by the classifier.
    ids = obs["sensor_data"]["wrist_camera"]["segmentation"][0, :, :, 0].cpu().numpy()
    true_mask = ids == env.obj.per_scene_id.item()
    arm = env.agent.controller.controllers["arm"]
    force = [vector(env.scene.get_pairwise_contact_forces(env.obj, robot.links_map[name]))
             for name in ("panda_leftfinger", "panda_rightfinger", "panda_hand")]
    record = {
        "qpos": vector(robot.get_qpos()), "qvel": vector(robot.get_qvel()),
        "cube_pose": vector(env.obj.pose.raw_pose), "cube_v": vector(env.obj.linear_velocity),
        "cube_omega": vector(env.obj.angular_velocity), "tcp_pose": vector(env.agent.tcp.pose.raw_pose),
        "goal_pose": vector(env.goal_region.pose.raw_pose),
        "target_qpos": vector(arm._target_qpos),
        "hand_contact_force": np.stack(force),
        "success": np.asarray(bool(env.evaluate()["success"].item())),
        "wrist_features": features,
        "cube_pixel_count_diagnostic": np.asarray(true_mask.sum()),
        "true_positive_pixels_diagnostic": np.asarray((detected & true_mask).sum()),
        "wrist_extrinsic_cv": obs["sensor_param"]["wrist_camera"]["extrinsic_cv"][0].cpu().numpy().copy(),
    }
    return record, np.concatenate((outside, wrist), axis=1)


def action_sequence(source, scale):
    action = np.array(source, dtype=np.float32, copy=True).reshape(100, 4)
    if not np.isfinite(action).all():
        raise ValueError("non-finite R2 action")
    if scale != 1:
        col = action[25:, 0]
        mask = col > 0
        col[mask] = np.clip(col[mask] * scale, -1.0, 1.0)
    return action


def encode_video(frames, destination, fps, caption):
    height, width, _ = frames[0].shape
    pad = 28
    command = ["ffmpeg", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
               "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height+pad}",
               "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-threads", "1", "-crf",
               "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for step, frame in enumerate(frames):
            header = np.zeros((pad, width, 3), dtype=np.uint8)
            cv2.putText(header, caption, (3, 10), cv2.FONT_HERSHEY_SIMPLEX, .30,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(header, f"step {step:03d}  t={step / fps:.2f}s  base | wrist",
                        (3, 23), cv2.FONT_HERSHEY_SIMPLEX, .30, (255, 255, 255), 1, cv2.LINE_AA)
            encoder.stdin.write(np.concatenate([header, frame], axis=0).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("incomplete E1 video")


def run_case(env, inputs, seed, condition, scale, out, tolerance, model_sha):
    name, factor, level = condition
    case_id = f"s{seed}-{name}-a{scale:.2f}"
    final = out / case_id
    if (final / "result.json").is_file():
        saved = json.loads((final / "result.json").read_text())
        if saved["r2_checkpoint_sha256"] != model_sha:
            raise ValueError("existing E1 output belongs to a different checkpoint")
        return
    work = out / f".attempt-{case_id}-{time.time_ns()}"
    work.mkdir()
    sim = env.unwrapped
    start = time.monotonic()
    obs, _ = env.reset(seed=seed)
    before, after = apply_condition(sim, factor, level)
    first, frame = observe(sim, obs)
    for key in ("qpos", "qvel", "cube_pose", "tcp_pose", "goal_pose"):
        np.testing.assert_allclose(first[key], inputs[key][0].ravel(), rtol=0, atol=tolerance)
    records, frames = [first], [frame]
    actions = action_sequence(inputs["action"], scale)
    for step, action in enumerate(actions, start=1):
        obs, _, _, truncated, _ = env.step(action[None, :])
        if bool(np.asarray(truncated).item()) != (step == len(actions)):
            raise ValueError(f"wrong horizon at step {step}")
        record, frame = observe(sim, obs)
        records.append(record)
        frames.append(frame)
    series = {key: np.stack([item[key] for item in records]) for key in first}
    fps = int(sim.control_freq)
    series["sim_time_s"] = np.arange(101) / fps
    np.savez_compressed(work / "trajectory.npz", action=actions, **series)
    encode_video(frames, work / "complete.mp4", fps, case_id)
    distance = np.linalg.norm(series["cube_pose"][:, :2] - series["goal_pose"][:, :2], axis=1)
    hits = np.flatnonzero(series["success"])
    rms_track = np.sqrt(np.mean((series["qpos"][1:, :7] - series["target_qpos"][1:]) ** 2))
    source_delta = np.linalg.norm(series["cube_pose"][:, :3] - inputs["cube_pose"][:, :3], axis=1)
    record = {
        "case": case_id, "seed": seed, "condition": name, "factor": factor, "level": level,
        "action_scale": scale, "r2_checkpoint_sha256": model_sha,
        "source_action_sha256_f32": hashlib.sha256(inputs["action"].astype("<f4").tobytes()).hexdigest(),
        "action_sha256_f32": hashlib.sha256(actions.astype("<f4").tobytes()).hexdigest(),
        "action_steps": len(actions), "frames": len(frames), "control_hz": fps,
        "sim_hz": int(sim.sim_freq), "success_once": bool(len(hits)), "success_at_end": bool(hits.size and hits[-1] == 100),
        "first_success_step": int(hits[0]) if hits.size else None,
        "end_distance_m": float(distance[-1]), "minimum_distance_m": float(distance.min()),
        "max_cube_delta_from_source_m": float(source_delta.max()),
        "tracking_rms_rad": float(rms_track),
        "wrist_visible_fraction": float((series["cube_pixel_count_diagnostic"] >= 4).mean()),
        "force_nonzero_steps": int((np.linalg.norm(series["hand_contact_force"][1:], axis=-1).max(1) > 1e-4).sum()),
        "nominal_properties": before, "effective_properties": after,
        "elapsed_s": time.monotonic() - start, "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (work / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    work.rename(final)
    print(case_id, f"{record['end_distance_m']:.4f} m", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", help="Process a subset of registered seeds")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    registered = config["development_seeds"] + config["test_seeds"]
    seeds = args.seed or registered
    if not set(seeds) <= set(registered) or len(args.checkpoint_sha256) != 64:
        raise ValueError("unregistered seed or invalid checkpoint digest")
    args.out.mkdir(parents=True, exist_ok=True)
    env = gym.make("PiperResearchPairedPush-v1", obs_mode="rgb+segmentation", control_mode=config["control"],
                   sim_backend=config["backend"], reconfiguration_freq=1, reward_mode="sparse",
                   render_mode="rgb_array", max_episode_steps=100, human_render_camera_configs={"shader_pack": "default"})
    try:
        for seed in seeds:
            with (args.out / f".lock-{seed}").open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                with np.load(args.episodes / f"seed-{seed}.npz", allow_pickle=False) as source:
                    inputs = {key: source[key] for key in ("action","cube_pose","qpos","qvel","goal_pose","tcp_pose")}
                for condition in config["conditions"]:
                    scales = [1.0] if condition[0] == "repeat" else config["candidates"]
                    for scale in scales:
                        run_case(env, inputs, seed, condition, scale, args.out,
                                 config["initial_tolerance"], args.checkpoint_sha256)
    finally:
        env.close()


if __name__ == "__main__":
    main()
