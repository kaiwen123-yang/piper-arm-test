"""Reconstitute the published EMA in an independent process and repeat its frozen test protocol."""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import torch
from robomimic.algo import algo_factory
from robomimic.config import config_factory
import robomimic.utils.obs_utils as ObsUtils

from checkpoint_delta import restore
from native_policy import Dataset,evaluate,LEFT,RIGHT,POSE,GRIP


def main(base, repo):
    run=base/"runs/r3/native-exterior"
    cfg=config_factory("diffusion_policy",dic=json.loads((run/"actual-config.json").read_text()))
    torch.set_num_threads(2)
    torch.manual_seed(cfg.train.seed)
    ObsUtils.initialize_obs_utils_with_config(cfg)
    shapes=OrderedDict(((LEFT,(3,128,128)),(RIGHT,(3,128,128)),(POSE,(6,)),(GRIP,(1,))))
    model=algo_factory(algo_name="diffusion_policy",config=cfg,obs_key_shapes=shapes,ac_dim=10,device=torch.device("cuda",0))
    receipt=restore(base/"runs/r3/r3-native-exterior.tar.zst",base/"data/r3/backbones/torch/hub/checkpoints/resnet50-0676ba61.pth",None,module=model.ema.averaged_model)
    data=Dataset(base/"data/r3/cache",json.loads((repo/"data_manifests/r3/episodes.json").read_text())["rows"])
    scores,episodes=evaluate(model,data,"test",cfg.train.seed+1000,0)
    original=json.loads((run/"test.json").read_text())
    prior={r["episode_id"]:r for r in original["episodes"]}
    def compare(reference, result):
        keys=[k for k in result[0] if k not in ("episode_id","windows")]
        return {k:max(abs(row[k]-reference[row["episode_id"]][k]) for row in result) for k in keys}
    historical=compare(prior,episodes)
    model.ema.averaged_model.load_state_dict(torch.load(run/"best-ema.pt",map_location="cpu",weights_only=True,mmap=True))
    direct_scores,direct_episodes=evaluate(model,data,"test",cfg.train.seed+1000,0)
    within=compare({r["episode_id"]:r for r in direct_episodes},episodes)
    out={"origin":"fresh model process, restore from backbone delta and repeat the same frozen test episodes; separately repeat evaluation from the original EMA in the same process, no training or reselection","test_episodes":len(episodes),"test_windows":sum(r["windows"] for r in episodes),"archive_macro":scores,"original_weight_macro_in_same_process":direct_scores,"cross_process_max_absolute_difference_by_metric":historical,"within_process_max_absolute_difference_by_metric":within,"cross_process_all_within_initial_1e-6_tolerance":max(historical.values())<=1e-6,"archive_sha256":receipt["archive_sha256"]}
    (repo/"reports/r3/native_replay.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("repo",type=Path)
    a=p.parse_args();main(a.base,a.repo)
