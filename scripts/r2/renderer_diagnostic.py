"""Measure the camera difference between source replay and the official policy setup."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import mani_skill.envs
import numpy as np
from PIL import Image, ImageDraw


def image_and_pose(env, seed):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    rgb = obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()
    state = np.concatenate([base.obj.pose.raw_pose.cpu().numpy().ravel(),
                            base.agent.robot.get_qpos().cpu().numpy().ravel(),
                            base.goal_region.pose.raw_pose.cpu().numpy().ravel()])
    return rgb, state


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    kwargs = dict(obs_mode="rgb", sim_backend="physx_cpu", control_mode="pd_ee_delta_pos",
                  reconfiguration_freq=1, max_episode_steps=100)
    # Separate mutable config dictionaries keep constructor defaults independent.
    train_view = gym.make("PushCube-v1", **kwargs, sensor_configs={}, human_render_camera_configs={},
                          shader_dir="default")
    eval_view = gym.make("PushCube-v1", **kwargs, sensor_configs={},
                         human_render_camera_configs={"shader_pack":"default"})
    pairs = []
    tiles = []
    try:
        for seed in range(56000, 56020):
            left, a = image_and_pose(train_view, seed)
            right, b = image_and_pose(eval_view, seed)
            state_error = float(np.max(np.abs(a-b)))
            if state_error > 1e-5:
                raise RuntimeError(f"reset mismatch {seed}: {state_error}")
            delta = np.abs(left.astype(float)-right.astype(float))
            pairs.append({"seed": seed, "max_reset_component_error": state_error,
                          "mean_absolute_rgb_levels": float(delta.mean()),
                          "fraction_pixels_any_rgb_difference": float(np.any(delta>0, axis=-1).mean())})
            if seed < 56003:
                tiles.append(np.concatenate((left, right), axis=0))
    finally:
        train_view.close()
        eval_view.close()
    sheet = Image.fromarray(np.concatenate(tiles, axis=1))
    canvas = Image.new("RGB",(sheet.width+112,sheet.height+22),"white")
    canvas.paste(sheet,(112,22))
    draw = ImageDraw.Draw(canvas)
    draw.text((4,72),"Replay RGB", fill="black")
    draw.text((4,205),"Policy RGB", fill="black")
    for n in range(len(tiles)):
        draw.text((116+n*128,4),str(56000+n),fill="black")
    canvas.save(args.output / "paired_rgb.png")
    (args.output / "paired_rgb.json").write_text(json.dumps({
        "task":"PushCube-v1", "type":"same-reset diagnostic; no action, policy or training",
        "seeds": pairs, "replay_shader":"default", "evaluation_sensor_shader":"minimal",
        "rgb_range":[0,255], "mean_absolute_rgb_levels":float(np.mean([x["mean_absolute_rgb_levels"] for x in pairs]))
    },indent=2)+"\n")


if __name__ == "__main__":
    main()
