"""Evaluate pre-registered stale-sensor shifts on frozen R1-C checkpoints."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from causal import predict, sequence_features, write_csv


def run(src, frozen, manifests, config, output):
    output.mkdir(parents=True,exist_ok=False)
    plan = json.loads(config.read_text())
    by_path = {e["episode"]:e for e in json.loads((manifests/"omx_manifest.json").read_text())["trajectories"]}
    split = json.loads((manifests/"causal_splits.json").read_text())
    checkpoints = {e["model_id"]:e for e in json.loads((frozen/"frozen_checkpoints.json").read_text())}
    rows = []
    for mass in plan["held_mass_g"]:
        for name in split[str(mass)]["unseen_test"]:
            path = src/name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == by_path[name]["content_sha256"]
            df = np.genfromtxt(path,delimiter=",",names=True,encoding="utf-8-sig")
            q = np.column_stack([np.rad2deg(df[f"pos{i}"]) for i in range(1,5)] + [df["aperture"]])
            g = np.column_stack([np.rad2deg(df[f"goal_pos{i}"]) for i in range(1,6)] + [df["goal_aperture"]])
            currents = np.column_stack([df[f"current{i}"] for i in range(1,6)])
            dt = np.diff(df["timestamp"])
            obs = np.column_stack([q,g,currents,np.r_[0.,dt]])
            bad = np.r_[0,np.cumsum((dt<=0)|(dt>.068))]
            for h in plan["forecast_horizons"]:
                t = np.arange(9,len(q)-h,4)
                first = 8+max(plan["observation_row_lags"])
                t = t[t>=first]
                t = t[bad[t+h]==bad[t-first]]
                act = g[t[:,None]+np.arange(h)]
                for model in plan["models"]:
                    n_obs = 8 if model == "history_ridge" else 1
                    key = f"m{mass}_{model}_h{h}"
                    weights = frozen/checkpoints[key]["checkpoint"]
                    assert hashlib.sha256(weights.read_bytes()).hexdigest() == checkpoints[key]["sha256"]
                    with np.load(weights) as params:
                        ref = None
                        for lag in plan["observation_row_lags"]:
                            latest = t-lag
                            past = obs[latest[:,None]+np.arange(1-n_obs,1)]
                            yhat = q[latest] + predict(params,sequence_features(past,act))
                            mae=np.abs(q[t+h]-yhat).mean(0)
                            arm, finger = float(mae[:4].mean()),float(mae[4])
                            if lag==1:
                                ref = (arm,finger)
                            rows.append(dict(held_mass_g=mass,episode=name,horizon=h,model=model,lag_rows=lag,
                                windows=len(t),mean_sensor_age_ms=float(np.mean(df["timestamp"][t]-df["timestamp"][latest])*1000),
                                arm_mae_deg=arm,finger_mae_mm=finger,
                                arm_change_from_lag1_deg=arm-ref[0],finger_change_from_lag1_mm=finger-ref[1]))
    write_csv(output/"per_episode.csv",rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["held_mass_g"],r["horizon"],r["model"],r["lag_rows"])].append(r)
    summary=[]
    for (mass,h,model,lag),rr in groups.items():
        out=dict(held_mass_g=mass,horizon=h,model=model,lag_rows=lag,episodes=len(rr),windows=sum(x["windows"] for x in rr))
        for key in ("mean_sensor_age_ms","arm_mae_deg","finger_mae_mm","arm_change_from_lag1_deg","finger_change_from_lag1_mm"):
            out[key]=statistics.mean(x[key] for x in rr)
        summary.append(out)
    write_csv(output/"summary.csv",summary)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for arg in ("src","frozen","manifests","config","output"):
        ap.add_argument("--"+arg,type=Path,required=True)
    run(**vars(ap.parse_args()))
