"""Check data invariance and a parameter-free command-target reference after the registered fits."""
import json
import sys
from pathlib import Path

import numpy as np
from learn import Examples,validation_indices


def compare(cache, manifest, learned):
    ds=Examples(cache,manifest,"wrist-response")
    grouped={}
    for eid,t in validation_indices(ds,"test",8):
        d=ds.arrays[eid]
        err=np.linalg.norm(d["action"][t+7,:3]-d["state"][t+8,:3])
        grouped.setdefault(eid,[]).append(float(err))
    by_mode={k:{r["episode_id"]:r["translation_l2_m"] for r in json.loads((learned/k/"test.json").read_text())["episodes"]} for k in ("state-response","wrist-response")}
    rows=[{"episode_id":ep,"windows":len(v),"last_command_l2_m":float(np.mean(v)),"state_model_l2_m":by_mode["state-response"][ep],"wrist_model_l2_m":by_mode["wrist-response"][ep]} for ep,v in sorted(grouped.items())]
    eid,t=ds.indices["validation"][0]
    keys=[(eid,t)];normal=ds.arrays[eid].copy()
    original=ds.arrays_for(keys)
    try:
        for key in ("state","wrist_rgb"):
            # Work on a short independent RAM copy; keep remote raw and caches immutable.
            altered=normal[key][:t+9].copy()
            altered[t+1:] = 0 if key=="wrist_rgb" else -100
            ds.arrays[eid][key]=altered
        changed=ds.arrays_for(keys)
        invariance={"decision_index":t,"mutations":"all measured state and wrist pixels at t+1 .. t+8 replaced on a RAM copy","scalar_model_input_unchanged":bool(np.array_equal(original[0],changed[0])),"wrist_model_input_unchanged":bool(np.array_equal(original[2],changed[2])),"future_target_changed":bool(not np.array_equal(original[1],changed[1]))}
    finally:
        ds.arrays[eid]=normal
    if not all(invariance[k] for k in ("scalar_model_input_unchanged","wrist_model_input_unchanged","future_target_changed")):
        raise ValueError("causality check failed")
    return {"kind":"post-hoc, parameter-free diagnostic after the registered fits; no model refit or reselection","definition":"predict observed xyz[t+8] as supplied candidate command xyz[t+7]","macro_last_command_l2_m":float(np.mean([r["last_command_l2_m"] for r in rows])),"wrist_beats_state_episodes":sum(r["wrist_model_l2_m"]<r["state_model_l2_m"] for r in rows),"wrist_beats_last_command_episodes":sum(r["wrist_model_l2_m"]<r["last_command_l2_m"] for r in rows),"future_measurements_invariance":invariance,"episodes":rows}


if __name__=="__main__":
    cache,manifest,run,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(compare(cache,json.loads(manifest.read_text()),run),indent=2)+"\n")
