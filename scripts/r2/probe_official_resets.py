"""Observe the seed, arm and cube at reset in upstream CPU vector evaluation."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from diffusion_policy.make_env import make_eval_envs
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper


class ResetInfo(gym.Wrapper):
    """Read diagnostics after reset without changing policy inputs or RNG."""
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        base = self.unwrapped
        info["probe_cube"] = base.obj.pose.p
        info["probe_qpos"] = base.agent.robot.get_qpos()
        info["probe_internal_seed"] = np.asarray(base._episode_seed).reshape(1)
        return obs, info


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    env = make_eval_envs("PushCube-v1", 3, "physx_cpu",
                         dict(control_mode="pd_ee_delta_pos", obs_mode="rgb", reward_mode="sparse",
                              render_mode="rgb_array", human_render_camera_configs={"shader_pack":"default"},
                              max_episode_steps=100), dict(obs_horizon=2),
                         wrappers=[ResetInfo, FlattenRGBDObservationWrapper])
    trials = []
    try:
        for index in range(4):
            _, info = env.reset()
            workers = [{"worker": j, "internal_seed": int(info["probe_internal_seed"][j]),
                        "qpos": np.asarray(info["probe_qpos"][j]).tolist(),
                        "cube_xyz": np.asarray(info["probe_cube"][j]).tolist()} for j in range(3)]
            trials.append({"reset": index, "workers": workers,
                           "distinct_internal_seeds":len(set(row["internal_seed"] for row in workers)),
                           "distinct_qpos": len({tuple(row["qpos"]) for row in workers}),
                           "distinct_cube_xyz":len({tuple(row["cube_xyz"]) for row in workers})})
    finally:
        env.close()
    args.out.write_text(json.dumps({"kind":"three-worker reset diagnostic on same upstream CPU wrapper",
        "policy_or_training":False, "explicit_reset_seed":None, "trials":trials},indent=2)+"\n")
    for row in trials:
        print(row["reset"],row["distinct_internal_seeds"],row["distinct_qpos"],row["distinct_cube_xyz"])


if __name__ == "__main__":
    main()
