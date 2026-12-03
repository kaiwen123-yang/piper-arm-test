"""Paired interventions on future recorded current in the published, frozen OMX evaluator."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml


def run(src, weights, out):
    src, weights, out = src.resolve(), weights.resolve(), out.resolve()
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == "ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd"
    out.mkdir(parents=True,exist_ok=False)
    os.chdir(src)
    cfg = yaml.safe_load((src/"configs/pick_place.yaml").read_text())
    tests = dict(cfg["test_datasets"])
    start = 24
    amount = 75.0
    for name, original in tests.items():
        path = out/(name+"_changed.csv")
        with open(original,newline="") as s, path.open("w",newline="") as d:
            reader = csv.DictReader(s)
            writer = csv.DictWriter(d,fieldnames=reader.fieldnames)
            writer.writeheader()
            for i,row in enumerate(reader):
                if i >= start:
                    for j in range(1,6):
                        key = "current"+str(j)
                        row[key] = str(float(row[key])+amount)
                writer.writerow(row)
        cfg["test_datasets"][name+"_changed"] = str(path)
    config = out/"probe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ,JAX_PLATFORMS="cpu",MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl")
    with (out/"evaluator.txt").open("w") as stream:
        subprocess.run([sys.executable,"evaluate_actuator.py","--config",str(config),"--model_path",str(weights),
                        "--output",str(out/"eval.json"),"--dump_rollout",str(out/"rollouts")],check=True,
                       stdout=stream,stderr=subprocess.STDOUT,env=env)
    results = []
    for name in tests:
        with np.load(out/"rollouts"/(name+"_rollout.npz")) as ref, np.load(out/"rollouts"/(name+"_changed_rollout.npz")) as changed:
            delta_q = np.abs(changed["sim_q"]-ref["sim_q"])
            delta_f = np.abs(changed["force_pred"]-ref["force_pred"])
            results.append(dict(episode=name,steps=len(delta_q),prefix_max_abs_joint=float(delta_q[:start].max()),
                                prefix_max_abs_force=float(delta_f[:start].max()),
                                affected_arm_mean_abs_deg=float(np.rad2deg(delta_q[start:,:4]).mean()),
                                affected_finger_mean_abs_mm=float(delta_q[start:,4].mean()*1000),
                                affected_Fz_mean_abs_N=float(delta_f[start:,2].mean())))
    (out/"telemetry_intervention.json").write_text(json.dumps(dict(backend="MJX JAX CPU for both members in same batch",
        release_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),intervention_from_input_row=start,
        current_offset_mA=amount,all_other_csv_fields_fixed=True,open_loop_commands_identical=True,
        results=results),indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for k in ("src","weights","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
