"""Report parameter-free and training-only affine references for the fixed one-step endpoint."""
import json
import sys
from pathlib import Path

import numpy as np
from learn import Examples,validation_indices


def predict_features(ds, ep, t):
    data=ds.arrays[ep]
    now=data["state"][t,:3]
    change=data["action"][t,:3]-now
    previous=now-data["state"][t-1,:3]
    return np.r_[1.,change,previous], data["state"][t+1,:3]-now


def audit(cache,manifest):
    ds=Examples(cache,manifest,"wrist-command1")
    X,Y=zip(*(predict_features(ds,ep,t) for ep,t in ds.indices["train"]))
    coef,*_=np.linalg.lstsq(np.asarray(X),np.asarray(Y),rcond=None)
    groups={}
    for ep,t in validation_indices(ds,"test",8):
        x,y=predict_features(ds,ep,t)
        errs=[np.linalg.norm(y),np.linalg.norm(x[1:4]-y),np.linalg.norm(x@coef-y)]
        groups.setdefault(ep,[]).append(errs)
    rows=[{"episode_id":ep,"windows":len(vals),**dict(zip(("hold_l2_m","command_l2_m","affine_l2_m"),np.mean(vals,0).tolist()))} for ep,vals in sorted(groups.items())]
    ep,t=ds.indices["validation"][0]; keys=[(ep,t)]
    arrays=ds.arrays[ep].copy()
    old=ds.arrays_for(keys)
    for key in ("state","wrist_rgb","action"):
        v=arrays[key][:t+3].copy()
        v[t+1:]=0 if key=="wrist_rgb" else -100
        ds.arrays[ep][key]=v
    changed=ds.arrays_for(keys)
    bounds={"mutations":"Replace all scalar state, wrist pixels and issued commands after t on an independent RAM copy","scalar_input_identical":bool(np.array_equal(old[0],changed[0])),"image_input_identical":bool(np.array_equal(old[2],changed[2])),"target_changed":not bool(np.array_equal(old[1],changed[1]))}
    if not all(bounds[k] for k in ("scalar_input_identical","image_input_identical","target_changed")):
        raise ValueError("causality check failed")
    return {"protocol":"configs/r3/command1_amendment.json","train_windows_for_affine":len(X),"affine_coefficients":coef.tolist(),"holdout_windows":sum(map(len,groups.values())),"macro_episode":{k:float(np.mean([row[k] for row in rows])) for k in ("hold_l2_m","command_l2_m","affine_l2_m")},"causality_test":bounds,"episodes":rows}


if __name__=="__main__":
    cache,manifest,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(audit(cache,json.loads(manifest.read_text())),indent=2)+"\n")
