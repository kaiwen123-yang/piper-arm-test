"""Inspect live validation closures and run the original indexing expressions on actual arrays."""
import argparse
import ast
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np


def execute_line(path, line, env):
    tree = ast.parse(path.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n,(ast.Assign,ast.Expr)) and n.lineno == line)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)


def assignment_line(path, statement):
    lines = [i for i,s in enumerate(path.read_text().splitlines(),1) if s.strip() == statement]
    if len(lines) != 1:
        raise ValueError(f"ambiguous pinned statement: {statement}")
    return lines[0]


class ReachedValidationClosure(Exception):
    pass


def run(src, out):
    os.chdir(src)
    sys.path.insert(0,str(src))
    import jax.numpy as jnp
    import pandas as pd
    import train_actuator_diffsim as trainer
    import evaluate_actuator as evaluator
    import yaml

    training = src/"train_actuator_diffsim.py"
    evaluation = src/"evaluate_actuator.py"
    cfg = yaml.safe_load((src/"configs/pick_place.yaml").read_text())
    dst = out.resolve()
    dst.mkdir(parents=True,exist_ok=False)
    writer_line = assignment_line(training,"writer = SummaryWriter(log_dir)")
    result = {"scope":"Live original trainer to construction of validate_step (no optimizer update); execute pinned original indexing expressions on original data arrays and perturb a future measured channel."}
    def trace(frame, event, argument):
        if frame.f_code is not trainer.main.__code__:
            return None
        if event != "line" or frame.f_lineno != writer_line:
            return trace
        sys.settrace(None)
        l = frame.f_locals
        closure = inspect.getclosurevars(l["validate_step"].__wrapped__).nonlocals
        arrays = inspect.getclosurevars(closure["loss_fn"]).nonlocals
        ctx = dict(q_traj_jax=arrays["q_traj_jax"],v_traj_jax=arrays["v_traj_jax"],
                   data_values_jax=arrays["data_values_jax"])
        evidence = []
        for start,end in l["val_boundaries"]:
            i = start + 64
            ctx.update(start_i=i, safe_indices=jnp.arange(i-8,i))
            for stmt in ("init_q = q_traj_jax[start_i]", "init_v = v_traj_jax[start_i]"):
                execute_line(training,assignment_line(training,stmt),ctx)
            hist_line = next(i for i,s in enumerate(training.read_text().splitlines(),1) if s.strip().startswith("hist_data = data_values_jax[safe_indices]"))
            execute_line(training,hist_line,ctx)
            iq,iv,hist = [np.asarray(ctx[k]) for k in ("init_q","init_v","hist_data")]
            evidence.append(dict(global_index=i,
                init_q_matches_train=bool(np.allclose(iq,l["train_q_traj"][i])),
                init_v_matches_train=bool(np.allclose(iv,l["train_v_traj"][i])),
                history_matches_train=bool(np.allclose(hist,l["train_data_values"][i-8:i])),
                max_abs_difference_from_val_init_q=float(np.max(np.abs(iq-l["val_q_traj"][i]))),
                max_abs_difference_from_val_init_v=float(np.max(np.abs(iv-l["val_v_traj"][i]))),
                max_abs_difference_from_val_history=float(np.max(np.abs(hist-l["val_data_values"][i-8:i])))))
        result["validation_init_history"] = evidence
        result["same_live_train_objects"] = {key:ctx[key] is l[key] for key in ("q_traj_jax","v_traj_jax","data_values_jax")}
        # Evaluate the original label expressions on identical time series across every retained trajectory.
        mismatch, total = 0,0
        for path in cfg["datasets"] + cfg["val_datasets"] + list(cfg["test_datasets"].values()):
            data = evaluator.load_csv_data(path)
            force = data["forces"]
            n = len(force)
            c = dict(gt_force_jax=force,idx=0,cur_rollout=n-1,batch_gt_force=[])
            execute_line(training,assignment_line(training,"batch_gt_force.append(gt_force_jax[idx+1:idx+1+cur_rollout])"),c)
            statement = "target_force[i] = data['forces'][i]"
            # Using an index array simply vectorizes the same original row access.
            c.update(data=data,i=np.arange(n-1),target_force=np.zeros_like(force))
            execute_line(evaluation,assignment_line(evaluation,statement),c)
            mismatch += int(np.any(c["batch_gt_force"][0] != c["target_force"][:-1],axis=1).sum())
            total += n-1
        result["force_alignment"] = dict(transitions=total,mismatched_target_rows_on_loaded_sequences=mismatch,
                                        train_target="F[t+1]",evaluator_target="F[t]")
        name = cfg["datasets"][0]
        df = pd.read_csv(name)
        q = l["train_q_traj"][:len(df)]
        dt = np.diff(df["timestamp"].to_numpy()).mean()
        backward = int(np.argmax(np.max(np.abs(np.diff(q,n=2,axis=0)),axis=1))) + 1
        forward = (q[backward+1]-q[backward])/dt
        past = (q[backward]-q[backward-1])/dt
        v = l["train_v_traj"][backward]
        result["initial_velocity_probe"] = dict(episode=name,row=backward,agrees_with_forward=bool(np.allclose(v,forward)),
            max_abs_difference_from_backward=float(np.abs(v-past).max()), mean_dt_s=float(dt))
        # Open one scheduled future row. Changing only recorded current changes original net input at that row.
        index=24
        csv_data=evaluator.load_csv_data(name)
        def built(offset):
            args = [csv_data["goal_positions"][index],csv_data["positions"][index],csv_data["aperture"][index]*1000,
                    csv_data["currents"][index]+offset,csv_data["velocities"][index],csv_data["volts"][index],
                    csv_data["temps"][index],csv_data["goal_aperture"][index]]
            return np.asarray(evaluator.build_features(*args))
        base,changed=built(0.0),built(75.0)
        result["released_feature_probe"] = dict(episode=name,query_row=0,future_row=index,changed_channels=np.flatnonzero(base!=changed).tolist(),
                                                candidate_command_and_state_fixed=True,delta_mA=75)
        result["sentinel_handling"] = dict(mask_invalid_force=cfg["mask_invalid_force"],
                                          training_rows=int(len(l["train_gt_force"])),
                                          invalid_xyz=(l["train_force_valid"]==0).sum(0).tolist(),
                                          invalid_replaced_by_zero=bool(np.all(l["train_gt_force"][l["train_force_valid"]==0]==0)))
        (dst/"index_probe.json").write_text(json.dumps(result,indent=2)+"\n")
        raise ReachedValidationClosure
    sys.argv = [str(training),"--train_config","configs/pick_place.yaml","--seed","0","--log_dir",str(dst/"audit-init"),"--model_out",str(dst/"no-model.pkl")]
    sys.settrace(trace)
    try:
        trainer.main()
    except ReachedValidationClosure:
        pass
    finally:
        sys.settrace(None)
    if not (dst/"index_probe.json").is_file():
        raise RuntimeError("The validation function was not reached")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--src",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.src.resolve(),args.out.resolve())
