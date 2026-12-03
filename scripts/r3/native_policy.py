"""Run the pinned DROID policy object on a grouped, finite-budget offline dataset."""
import argparse
import json
import os
import random
import resource
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from robomimic.algo import algo_factory
from robomimic.config import config_factory
import robomimic.utils.obs_utils as ObsUtils


def write(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


LEFT="camera/image/varied_camera_1_left_image"
RIGHT="camera/image/varied_camera_2_left_image"
POSE="robot_state/cartesian_position"
GRIP="robot_state/gripper_position"


class Dataset:
    def __init__(self, cache, rows):
        self.data={}
        self.indices={s:[] for s in ("train","validation","test")}
        for row in rows:
            if not row["eligible"]:
                continue
            ep=row["episode_id"]
            d={key:np.load(cache/ep/(key+".npy"),mmap_mode="r") for key in ("external_1_rgb","external_2_rgb","action","raw_state")}
            d["language"]=json.loads((cache/ep/"language.json").read_text())
            self.data[ep]=d
            if row["split"]=="train":
                self.indices["train"].extend((ep,t) for t in range(row["frames"]))
            else:
                # Fixed held-out windows exclude padded ends for a physical-unit comparison.
                self.indices[row["split"]].extend((ep,t) for t in range(1,row["frames"]-15,16))
        train_eps={ep for ep,_ in self.indices["train"]}
        all_train=np.concatenate([self.data[ep]["action"] for ep in sorted(train_eps)])
        self.min=all_train.min(axis=0)
        self.max=all_train.max(axis=0)
        self.bounds=np.maximum(self.max-self.min,1e-8)

    def normalize(self,x):
        y=np.clip(2*(x-self.min)/(self.bounds+1e-8)-1,-1,1)
        y[...,9]=x[...,9]
        return y

    def denormalize(self,y):
        x=(y+1)*self.bounds/2+self.min
        x[...,9]=y[...,9]
        return x

    def batch(self,keys):
        batch={k:[] for k in (LEFT,RIGHT,POSE,GRIP,"raw_language","pad_mask")}
        actions=[]; actual=[]; xyz=[]
        for ep,t in keys:
            d=self.data[ep]
            ti=[max(0,t-1),t]
            ta=np.clip(np.arange(t,t+16),0,len(d["action"])-1)
            for label,key in [(LEFT,"external_1_rgb"),(RIGHT,"external_2_rgb")]:
                batch[label].append(d[key][ti].astype(np.float32)/255.)
            state=d["raw_state"][ti]
            batch[POSE].append(state[:,:6]); batch[GRIP].append(state[:,6:])
            batch["pad_mask"].append(np.array([[t>0],[True]],np.float32))
            batch["raw_language"].append(d["language"][t].encode())
            action=d["action"][ta]
            actions.append(self.normalize(action));actual.append(action[1:9]);xyz.append(state[-1,:3])
        obs={k:torch.from_numpy(np.stack(v)) if k!="raw_language" else v for k,v in batch.items()}
        return {"obs":obs,"actions":torch.from_numpy(np.stack(actions))},np.stack(actual),np.stack(xyz)


def evaluate(model, ds, split, seed, device):
    model.set_eval()
    cases={}
    with torch.no_grad(),torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed)
        keys=ds.indices[split]
        for j in range(0,len(keys),4):
            chunk=keys[j:j+4]
            # Native DistilBERT .squeeze() assumes B>1. Duplicate the final input solely for padding.
            actual_batch=chunk if len(chunk)>1 else chunk*2
            batch,y,xyz=ds.batch(actual_batch)
            processed=model.process_batch_for_training(batch)
            processed=model.postprocess_batch_for_training(processed,obs_normalization_stats=None)
            pred_norm=model._get_action_trajectory(processed["obs"]).float().cpu().numpy()
            predicted=ds.denormalize(pred_norm)
            for i,(eid,t) in enumerate(chunk):
                d=predicted[i]-y[i]
                cases.setdefault(eid,[]).append({
                    "normalized_mse":float(np.mean((pred_norm[i]-ds.normalize(y[i]))**2)),
                    "translation_l2_m":float(np.linalg.norm(d[...,:3],axis=-1).mean()),
                    "hold_translation_l2_m":float(np.linalg.norm(xyz[i]-y[i,...,:3],axis=-1).mean()),
                    "rotation6d_mae":float(np.mean(abs(d[...,3:9]))),
                    "gripper_mae":float(np.mean(abs(d[...,9])))
                })
    episodes=[{"episode_id":ep,"windows":len(values),**{k:float(np.mean([v[k] for v in values])) for k in values[0]}} for ep,values in sorted(cases.items())]
    means={k:float(np.mean([r[k] for r in episodes])) for k in episodes[0] if k not in ("episode_id","windows")}
    return means,episodes


def main(a):
    opts=json.loads(a.protocol.read_text())
    cfgdata=json.loads(a.generated.read_text())
    cfgdata["train"].update(seed=opts["seed"],batch_size=opts["native"]["batch"],data_path=str(a.cache.parent/"droid_100"),dataset_names=["r2d2_faceblur"],shuffle_buffer_size=None)
    cfgdata["experiment"]["logging"].update(log_wandb=False,log_tb=False)
    cfg=config_factory("diffusion_policy",dic=cfgdata)
    ObsUtils.initialize_obs_utils_with_config(cfg)
    a.out.mkdir(exist_ok=False,parents=True);write(a.out/"actual-config.json",cfgdata)
    ds=Dataset(a.cache,json.loads(a.manifest.read_text())["rows"])
    write(a.out/"normalization.json",{"min":ds.min.tolist(),"max":ds.max.tolist(),"source":"eligible training episodes only"})
    seed=opts["seed"]; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    rng=np.random.default_rng(seed);device=torch.device("cuda",0)
    model=algo_factory(algo_name="diffusion_policy",config=cfg,obs_key_shapes=OrderedDict(((LEFT,(3,128,128)),(RIGHT,(3,128,128)),(POSE,(6,)),(GRIP,(1,)))),ac_dim=10,device=device)
    start=time.perf_counter();begin=datetime.now().astimezone().isoformat();best=float("inf");trace=[]
    for step in range(1,opts["native"]["updates"]+1):
        model.set_train()
        ids=rng.integers(len(ds.indices["train"]),size=opts["native"]["batch"])
        batch,_,_=ds.batch([ds.indices["train"][i] for i in ids])
        mb=model.process_batch_for_training(batch)
        mb=model.postprocess_batch_for_training(mb,obs_normalization_stats=None)
        if step==1:
            write(a.out/"input-check.json",{"left_range_before_model_postprocess":[float(batch["obs"][LEFT].min()),float(batch["obs"][LEFT].max())],"left_range_after_model_postprocess":[float(mb["obs"][LEFT].min()),float(mb["obs"][LEFT].max())],"model_rgb_shape":list(mb["obs"][LEFT].shape),"model_declared_inputs":list(model.obs_shapes)})
        metrics=model.train_on_batch(mb,epoch=1)
        if step==1 or step%8==0:
            row={"step":step,"loss":float(metrics["losses"]["l2_loss"].item()),"elapsed_s":time.perf_counter()-start}
            trace.append(row);print(row,flush=True)
        if step%opts["native"]["checkpoint_interval"]==0:
            val,_=evaluate(model,ds,"validation",seed+1000,0)
            trace[-1]["validation"]=val
            if val["normalized_mse"]<best:
                best=val["normalized_mse"];best_step=step
                # Only the native inference weights are exported. No exact training resume is claimed.
                torch.save(model.ema.averaged_model.state_dict(),a.out/"best-ema.pt")
            write(a.out/"history.json",trace)
    model.ema.averaged_model.load_state_dict(torch.load(a.out/"best-ema.pt",map_location=device,weights_only=True))
    test,episodes=evaluate(model,ds,"test",seed+1000,0)
    torch.cuda.synchronize()
    result={"model":"native-exterior-policy","protocol_kind":"research_protocol","start":begin,"end":datetime.now().astimezone().isoformat(),"selection_step":best_step,"best_val":best,"test_episodes":len(episodes),"test_windows":sum(r["windows"] for r in episodes),"updates":opts["native"]["updates"],"seed":seed,"metrics_macro_episode":test,"gpu_peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"gpu_peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,"rss_peak_MiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"elapsed_s":time.perf_counter()-start,"closed_loop_success":None}
    write(a.out/"test.json",{"summary":result,"episodes":episodes});print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("protocol","generated","cache","manifest","out"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
