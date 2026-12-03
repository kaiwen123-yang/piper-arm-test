"""Restrict frozen one-command scoring to raw rows where the collector called env.step."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import requests
import torch

from command1_references import predict_features
from download import URL,fetch,list_objects
from learn import Examples, Predictor, evaluate
from prepare import numeric,sha
from records import episodes


def raw_paths(source, rows):
    sites=sorted({r["lab"] for r in rows if r["split"]=="test"})
    pending=set(sites)
    result=[]; absent=[]
    by_id={r["episode_id"]:r for r in rows}
    raw_root="robotics/droid_raw/1.0.1/"
    listing=requests.get(URL,params={"prefix":raw_root,"delimiter":"/","fields":"prefixes"},timeout=30)
    listing.raise_for_status()
    raw_sites={p.rstrip("/").rsplit("/",1)[-1] for p in listing.json()["prefixes"]}
    alternatives=sorted(raw_sites-{r["lab"] for r in rows})
    for shard in sorted(source.glob("*of-00031")):
        for rec,_ in episodes(shard):
            path=Path(rec["episode_metadata/file_path"].bytes_list.value[0].decode())
            lab,outcome,day,session=path.parts[-5:-1]
            if lab not in pending:
                continue
            suffix="/".join((lab,outcome,day,session))
            eid=sha(suffix.encode())[:16]
            assert by_id[eid]["split"]=="test"
            raw_labs=[lab] if lab in raw_sites else alternatives
            objs=[]
            for raw_site in raw_labs:
                objs.extend(list_objects(raw_root+"/".join((raw_site,outcome,day,session,"trajectory.h5"))))
            if not objs:
                absent.append(eid)
                continue
            if len(objs)!=1:raise ValueError("ambiguous raw object")
            result.append((eid,lab,objs[0],numeric(rec,"action_dict/cartesian_position",6),numeric(rec,"observation/cartesian_position",6)))
            pending.remove(lab)
            if not pending: return result,absent
    return result,absent


def run(base, repo):
    data=base/"data/r3"
    manifest=json.loads((repo/"data_manifests/r3/episodes.json").read_text())
    selected,absent=raw_paths(data/"droid_100/1.0.0",manifest["rows"])
    objects=[]; sets={"issued":[],"skipped":[]}; rows=[]
    for eid,site,obj,commands,states in selected:
        result=fetch(obj,data); objects.append(result)
        with h5py.File(data/obj["name"].removeprefix("robotics/")) as h:
            n=len(commands)
            raw_cmd=h["action/cartesian_position"][:]
            raw_state=h["observation/robot_state/cartesian_position"][:]
            offsets=[]
            for start in range(max(len(raw_cmd)-n+1,0)):
                if np.allclose(raw_cmd[start:start+n],commands,rtol=0,atol=3e-6) and np.allclose(raw_state[start:start+n],states,rtol=0,atol=3e-6):
                    offsets.append(start)
            if len(offsets)!=1:
                rows.append({"episode_id":eid,"site":site,"raw_frames":len(raw_cmd),"rlds_frames":n,"aligned":False})
                continue
            i=offsets[0]
            skip=h["observation/timestamp/skip_action"][i:i+n]
            valid=range(1,n-1,8)
            for t in valid:
                sets["skipped" if skip[t] else "issued"].append((eid,t))
            rows.append({"episode_id":eid,"site":site,"published_raw_site_directory":Path(obj["name"]).parts[-5],"raw_frames":len(raw_cmd),"rlds_frames":n,"aligned":True,"raw_offset":i,"skip_action_frames":int(skip.sum()),"issued_sampled":int(sum(not skip[t] for t in valid)),"skipped_sampled":int(sum(skip[t] for t in valid))})
    (repo/"data_manifests/r3/raw_holdout_objects.json").write_text(json.dumps(objects,indent=2)+"\n")
    coef=np.asarray(json.loads((repo/"reports/r3/command1_references.json").read_text())["affine_coefficients"])
    output={"selection":"first available original shard/record order per held-out site, chosen without model outcome; report failures to match; no optimization or checkpoint reselection","raw_data_version":"1.0.1","missing_raw_candidates":absent,"episodes":rows,"groups":{}}
    for label,keys in sets.items():
        if not keys: continue
        direct={}
        ds=Examples(data/"cache",manifest,"state-command1")
        for ep,t in keys:
            x,y=predict_features(ds,ep,t)
            direct.setdefault(ep,[]).append([np.linalg.norm(y),np.linalg.norm(x[1:4]-y),np.linalg.norm(x@coef-y)])
        unit={ep:dict(zip(("hold_l2_m","command_l2_m","affine_l2_m"),np.mean(vals,axis=0).tolist())) for ep,vals in direct.items()}
        for m in ("state-command1","wrist-command1"):
            model_dir=base/"runs/r3"/m
            ds=Examples(data/"cache",manifest,m)
            n=json.loads((model_dir/"normalization.json").read_text())
            norm=[np.asarray(n[k],dtype=np.float32) for k in ("x_mean","x_std","y_mean","y_std")]
            model=Predictor(len(norm[0]),3).to("cuda")
            model.load_state_dict(torch.load(model_dir/"best.pt",map_location="cuda",weights_only=True))
            _,episodes_=evaluate(model,ds,keys,norm,torch.device("cuda"))
            for row in episodes_:
                unit[row["episode_id"]][m+"_l2_m"]=row["translation_l2_m"]
        output["groups"][label]={"windows":len(keys),"episodes":unit,"macro":{k:float(np.mean([r[k] for r in unit.values()])) for k in next(iter(unit.values()))}}
    (repo/"reports/r3/issued_raw_check.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("repo",type=Path)
    a=p.parse_args();run(a.base,a.repo)
