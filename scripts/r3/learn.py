"""Fit fixed-budget single-wrist behavior cloning and causal response baselines."""
import argparse
import json
import random
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn


def stamp():
    return datetime.now(timezone.utc).astimezone().isoformat()


def save_json(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


class Examples:
    def __init__(self, cache, manifest, mode):
        self.mode=mode
        self.horizon=16 if mode=="wrist-policy" else (1 if mode.endswith("command1") else 8)
        self.arrays={}
        self.indices={split:[] for split in ["train","validation","test"]}
        for row in manifest["rows"]:
            if mode=="wrist-policy" and not row["eligible"]:
                continue
            ep=row["episode_id"]
            self.arrays[ep]={k:np.load(cache/ep/(k+".npy"),mmap_mode="r") for k in ("state","action","wrist_rgb")}
            end=row["frames"]-self.horizon+(mode=="wrist-policy")
            self.indices[row["split"]].extend((ep,t) for t in range(1,end))

    def arrays_for(self, keys, vision=True):
        states=[]; conditions=[]; targets=[]; images=[]; origins=[]
        for ep,t in keys:
            data=self.arrays[ep]
            hist=data["state"][t-1:t+1]
            acts=data["action"][t:t+self.horizon]
            origin=hist[-1]
            origins.append(origin)
            states.append(hist.ravel())
            if self.mode=="wrist-policy":
                targets.append(acts-origin)
            else:
                conditions.append((acts-origin).ravel())
                targets.append(data["state"][t+self.horizon,:3]-origin[:3])
            if vision and not self.mode.startswith("state-"):
                images.append(data["wrist_rgb"][t-1:t+1])
        x=np.stack(states)
        if conditions:
            x=np.column_stack((x,conditions))
        return x,np.stack(targets),np.stack(images) if images else None,np.stack(origins)


class Predictor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.visual=nn.Sequential(nn.Conv2d(6,16,5,2),nn.ReLU(),nn.Conv2d(16,24,3,2),nn.ReLU(),
            nn.Conv2d(24,32,3,2),nn.ReLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(128,32),nn.ReLU())
        self.layers=nn.Sequential(nn.Linear(input_dim+32,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,output_dim))

    def forward(self, x, image):
        if image is None:
            features=x.new_zeros((len(x),32))
        else:
            image=image.permute(0,1,4,2,3).reshape(len(x),6,64,64).float()/255
            features=self.visual(image)
        return self.layers(torch.cat((x,features),dim=-1))


def tensors(arr, device):
    return torch.as_tensor(arr,device=device) if arr is not None else None


def validation_indices(dataset, split, stride):
    return [(ep,t) for ep,t in dataset.indices[split] if (t-1)%stride==0]


def evaluate(model, dataset, indices, norm, device):
    model.eval()
    cases={}
    xmean,xstd,ymean,ystd=norm
    with torch.no_grad():
        for first in range(0,len(indices),64):
            batch=indices[first:first+64]
            x,y,pix,_=dataset.arrays_for(batch)
            yhat_norm=model(tensors((x-xmean)/xstd,device),tensors(pix,device)).cpu().numpy().reshape(y.shape)
            yhat=yhat_norm*ystd+ymean
            d=yhat-y
            held=-y
            for i,(ep,t) in enumerate(batch):
                items=cases.setdefault(ep,[])
                metrics={"normalized_mse":float(np.mean(np.square(d[i]/ystd))),"translation_l2_m":float(np.linalg.norm(d[i,...,:3],axis=-1).mean()),"hold_translation_l2_m":float(np.linalg.norm(held[i,...,:3],axis=-1).mean())}
                if dataset.mode=="wrist-policy":
                    metrics.update(rotation6d_mae=float(np.abs(d[i,:,3:9]).mean()),gripper_mae=float(np.abs(d[i,:,9]).mean()))
                items.append(metrics)
    rows=[]
    for ep,values in sorted(cases.items()):
        rows.append({"episode_id":ep,"windows":len(values),**{key:float(np.mean([v[key] for v in values])) for key in values[0]}})
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("episode_id","windows")}
    return means,rows


def train(cache, manifest, config, output, mode):
    output.mkdir(parents=True,exist_ok=False)
    policy=mode=="wrist-policy"
    options=config["wrist" if policy else "response"]
    device=torch.device("cuda")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    rng=np.random.default_rng(config["seed"])
    torch.manual_seed(config["seed"])
    ds=Examples(cache,manifest,mode)
    train_keys=ds.indices["train"]
    x,y,_,_=ds.arrays_for(train_keys,vision=False)
    xmean=x.mean(axis=0,dtype=np.float64).astype(np.float32)
    xstd=np.maximum(x.std(axis=0,dtype=np.float64),1e-5).astype(np.float32)
    axis=(0,1) if policy else 0
    ymean=y.mean(axis=axis,dtype=np.float64).astype(np.float32)
    ystd=np.maximum(y.std(axis=axis,dtype=np.float64),1e-5).astype(np.float32)
    norm=(xmean,xstd,ymean,ystd)
    model=Predictor(x.shape[1],int(np.prod(y.shape[1:]))).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=options["lr"],weight_decay=1e-4)
    del x,y
    save_json(output/"normalization.json",{n:a.tolist() for n,a in zip(("x_mean","x_std","y_mean","y_std"),norm)})
    val=validation_indices(ds,"validation",8)
    started=stamp()
    start=time.perf_counter()
    best=float("inf"); best_step=None; trace=[]
    for step in range(1,options["updates"]+1):
        model.train()
        ids=rng.integers(len(train_keys),size=options["batch"])
        keys=[train_keys[i] for i in ids]
        x,y,pix,_=ds.arrays_for(keys)
        y_norm=tensors((y-ymean)/ystd,device)
        pred=model(tensors((x-xmean)/xstd,device),tensors(pix,device)).reshape_as(y_norm)
        loss=nn.functional.mse_loss(pred,y_norm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step==1 or step%20==0:
            trace.append({"step":step,"train_batch_normalized_mse":loss.item()})
        if step%options["checkpoint_interval"]==0:
            metrics,_=evaluate(model,ds,val,norm,device)
            print(mode,step,"validation",metrics,flush=True)
            trace[-1].update(validation=metrics)
            if metrics["normalized_mse"]<best:
                best=metrics["normalized_mse"];best_step=step
                torch.save(model.state_dict(),output/"best.pt")
            torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":step,"numpy_sampler":rng.bit_generator.state,"torch_cpu_rng":torch.get_rng_state(),"torch_cuda_rng":torch.cuda.get_rng_state(),"best_val":best,"best_step":best_step},output/"latest-training-state.pt")
            save_json(output/"history.json",trace)
    model.load_state_dict(torch.load(output/"best.pt",weights_only=True,map_location=device))
    test=validation_indices(ds,"test",8)
    metrics,episodes=evaluate(model,ds,test,norm,device)
    torch.cuda.synchronize()
    summary={"model":mode,"protocol_kind":"research_protocol","started":started,"ended":stamp(),"seed":config["seed"],"updates":options["updates"],"batch":options["batch"],"selection_step":best_step,"validation_normalized_mse":best,"train_windows":len(train_keys),"validation_windows":len(val),"test_windows":len(test),"test_episodes":len(episodes),"metrics_macro_episode":metrics,"gpu_peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"gpu_peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,"rss_peak_MiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"elapsed_s":time.perf_counter()-start,"parameter_count":sum(v.numel() for v in model.parameters()),"closed_loop_success":None}
    save_json(output/"test.json",{"summary":summary,"episodes":episodes})
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for v in ("cache","manifest","config","output"):
        p.add_argument(v,type=Path)
    p.add_argument("mode",choices=["wrist-policy","state-response","wrist-response","state-command1","wrist-command1"])
    a=p.parse_args()
    train(a.cache,json.loads(a.manifest.read_text()),json.loads(a.config.read_text()),a.output,a.mode)
