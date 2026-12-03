"""Trajectory-grouped OMX response and current load-label baselines. Run on d54."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_episodes(source, manifest, cfg):
    dataset = {}
    entries = []
    hashes = set()
    signatures = set()
    for path in sorted(source.glob("data/weight/pick_place_*/*/*.csv")):
        name = path.relative_to(source).as_posix()
        if path.parent.name not in ("train", "validation", "test"):
            continue
        data = np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8-sig")
        q_names = ["pos" + str(i) for i in range(1, 5)] + ["aperture"]
        command_names = ["goal_pos" + str(i) for i in range(1, 6)] + ["goal_aperture"]
        current_names = ["current" + str(i) for i in range(1, 6)]
        q = np.column_stack([data[k] for k in q_names])
        commands = np.column_stack([data[k] for k in command_names])
        current = np.column_stack([data[k] for k in current_names])
        q[:, :4] = np.rad2deg(q[:, :4])
        commands[:, :5] = np.rad2deg(commands[:, :5])
        stamp = data["timestamp"]
        force = data["force_z"]
        mass_match = re.search(r"_(\d+)g/", name)
        mass = int(mass_match[1]) if mass_match else 0
        if not (np.isfinite(q).all() and np.isfinite(commands).all() and np.isfinite(current).all() and np.isfinite(stamp).all()):
            raise ValueError(f"non-finite required sensor / command fields in {name}")
        # Re-encoding and absolute clock shifts do not change this signature.
        canonical = np.column_stack([q, commands, current]).round(5).astype("<f8").tobytes()
        signature = hashlib.sha256(canonical).hexdigest()
        sha = digest(path)
        if sha in hashes or signature in signatures:
            raise ValueError(f"duplicate source trajectory before split: {name}")
        hashes.add(sha)
        signatures.add(signature)
        dt = np.diff(stamp)
        observed = np.column_stack([q, commands, current, np.r_[0.0, dt]])
        dt_errors = (dt <= 0) | (dt > cfg["max_adjacent_gap_seconds"])
        bad_prefix = np.r_[0, np.cumsum(dt_errors)]
        dataset[name] = dict(q=q, g=commands, observed=observed, stamp=stamp, f=force, bad=bad_prefix, mass=mass)
        entry = dict(episode=name, content_sha256=sha, quantized_action_feedback_sha256=signature, bytes=path.stat().st_size,
                     mass_g=mass, official_split=path.parent.name, rows=len(stamp), start_s=float(stamp[0]),
                     end_s=float(stamp[-1]), dt_min_s=float(dt.min()), dt_median_s=float(np.median(dt)),
                     dt_max_s=float(dt.max()), discontinuities=int(dt_errors.sum()), missing={},
                     valid_force_labels_xyz=[int(np.sum(np.isfinite(data[k]) & (data[k] != -999))) for k in ("force_x","force_y","force_z")])
        entry["missing"] = {k:int((~np.isfinite(data[k])).sum()) for k in data.dtype.names if not np.isfinite(data[k]).all()}
        entries.append(entry)
    if len(entries) != 50 or sorted({x["mass_g"] for x in entries}) != sorted(cfg["known_masses_g"]):
        raise ValueError("OMX pick_place expected 50 trajectories and five load conditions")
    manifest.mkdir(parents=True, exist_ok=True)
    write_json(manifest/"omx_manifest.json", dict(source="https://github.com/Frank-ZY-Dou/Dynamics-Modeling",
        upstream_commit=cfg["official_source"], data_origin="public_recording", sha256_method="complete file bytes",
        canonical_dedup="SHA256 of all commands, actual joint positions and currents rounded to 5 decimals, same row order; ignores timestamps and CSV serialization. Distinct demonstrations of similar behavior can remain.",
        frame="OMX joint coordinates", command_fields=command_names, state_fields=q_names, current_fields=current_names,
        raw_units="arm/servo angles rad, aperture mm, current mA, relative recording timestamps seconds",
        sensor_available_at=None, sensor_receive_time=None, command_bus_issue_time=None,
        force_label="Nominal payload-derived Fz only during annotated intervals; official sentinel -999 is masked by channel here.",
        attached_fields=list(data.dtype.names), source_license="NeuralActuator/LICENSE and docs/dataset.md at pinned revision; see upstream for dataset terms.",
        trajectories=entries))
    splits = {}
    for held in cfg["heldout_mass_g"]:
        group = {x:[] for x in ("train","validation","seen_test","unseen_test")}
        for row in entries:
            key = "unseen_test" if row["mass_g"] == held else row["official_split"]
            if key == "test":
                key = "seen_test"
            group[key].append(row["episode"])
        assert [len(group[k]) for k in group] == [32,4,4,10]
        splits[str(held)] = group
    write_json(manifest/"causal_splits.json", splits)
    return dataset, splits


def sequence_features(past_observations, candidate_commands):
    return np.column_stack([past_observations.reshape(len(past_observations), -1),
                            candidate_commands.reshape(len(candidate_commands), -1)])


def forecast_samples(ep, horizon, model, cfg, stride=None):
    history = cfg["history"]
    stride = cfg["stride"] if stride is None else stride
    anchors = np.arange(history + 1, len(ep["q"]) - horizon, stride)
    use = ep["bad"][anchors+horizon] == ep["bad"][anchors-history-1]
    anchors = anchors[use]
    lag = history if model == "history_ridge" else 1
    past = ep["observed"][anchors[:,None] + np.arange(-lag,0)]
    candidate = ep["g"][anchors[:,None] + np.arange(horizon)]
    x = sequence_features(past, candidate)
    y = ep["q"][anchors+horizon] - ep["q"][anchors-1]
    return x, y, anchors


def concurrent_force(ep, cfg):
    anchors = np.arange(cfg["history"] + 1, len(ep["q"]), cfg["stride"])
    force = ep["f"][anchors]
    eligible = np.isfinite(force) & (force != -999)
    eligible &= ep["bad"][anchors] == ep["bad"][anchors-cfg["history"]]
    anchors = anchors[eligible]
    past = ep["observed"][anchors[:,None] + np.arange(1-cfg["history"],1)]
    return past.reshape(len(anchors), cfg["history"]*ep["observed"].shape[1]), ep["f"][anchors,None], anchors


def ridge_candidates(xs, ys, lambdas):
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    xm, xs = x.mean(0), x.std(0)
    xs[xs < 1e-8] = 1
    ym, ys = y.mean(0), y.std(0)
    ys[ys < 1e-8] = 1
    xn, yn = (x-xm)/xs, (y-ym)/ys
    gram, rhs = xn.T @ xn / len(xn), xn.T @ yn / len(xn)
    for lam in lambdas:
        weights = np.linalg.solve(gram + lam*np.eye(gram.shape[0]), rhs)
        yield dict(xm=xm,xs=xs,ym=ym,ys=ys,weights=weights,lam=np.asarray(lam))


def predict(params, x):
    return ((x-params["xm"])/params["xs"] @ params["weights"])*params["ys"] + params["ym"]


def fit_models(group, samples, cfg, out, model_id):
    train = [samples[n] for n in group["train"] if len(samples[n][1])]
    val = [samples[n] for n in group["validation"] if len(samples[n][1])]
    if not train or not val:
        raise ValueError(f"missing eligible training or validation windows in {model_id}")
    best_score, best = float("inf"), None
    all_scores = []
    for params in ridge_candidates([v[0] for v in train], [v[1] for v in train], cfg["lambda_grid"]):
        score = float(np.mean([np.abs((predict(params,x)-y)/params["ys"]).mean() for x,y,_ in val]))
        all_scores.append(dict(lambda_value=float(params["lam"]),validation_macro_standardized_mae=score))
        if score < best_score:
            best_score, best = score, params
    p = out / (model_id + ".npz")
    np.savez_compressed(p, **best)
    return dict(model_id=model_id, checkpoint=p.name, sha256=digest(p), selected_lambda=float(best["lam"]),
                train_windows=sum(len(y) for _,y,_ in train), validation_windows=sum(len(y) for _,y,_ in val),
                validation_grid=all_scores)


def metric_row(held, name, split, model, horizon, adapt, err):
    mae = np.abs(err).mean(0)
    return dict(held_mass_g=held, split=split, episode=name, model=model, horizon=horizon, completed_for_bias=adapt,
                windows=len(err), arm_mae_deg=float(mae[:4].mean()), j1_deg=float(mae[0]), j2_deg=float(mae[1]),
                j3_deg=float(mae[2]), j4_deg=float(mae[3]), finger_mae_mm=float(mae[4]),
                finite_fraction=float(np.isfinite(err).all(1).mean()))


def score_forecasts(held, name, split, ep, model, horizon, params, cfg):
    x, y, t = forecast_samples(ep, horizon, model, cfg)
    residual = y - predict(params, x)
    rows = [metric_row(held,name,split,model,horizon,0,residual)]
    if model != "history_ridge":
        return rows
    # Same queries across all adaptation budgets. Discontinuous history is discarded.
    dense_x, dense_y, dense_t = forecast_samples(ep, horizon, model, cfg, stride=1)
    dense_err = dense_y - predict(params,dense_x)
    budgets = cfg["adaptation_completed_transitions"]
    last = np.searchsorted(dense_t+horizon, t-1, side="right")
    mask = last >= max(budgets)
    safe_indices = np.maximum(last-max(budgets),0)
    mask &= ep["bad"][dense_t[safe_indices]] == ep["bad"][t]
    ends = last[mask]
    if not len(ends):
        return rows
    prefix = np.vstack([np.zeros((1,dense_err.shape[1])),np.cumsum(dense_err,axis=0)])
    for k in budgets:
        bias = (prefix[ends]-prefix[ends-k])/k if k else 0.0
        rows.append(metric_row(held,name,split,"history_ridge_past_bias",horizon,k,residual[mask]-bias))
    return rows


def aggregate(rows, cfg):
    keys = sorted({(r["held_mass_g"],r["split"],r["model"],r["horizon"],r["completed_for_bias"]) for r in rows})
    output = []
    for held,split,model,h,k in keys:
        subset = [r for r in rows if (r["held_mass_g"],r["split"],r["model"],r["horizon"],r["completed_for_bias"]) == (held,split,model,h,k)]
        paired_rng = np.random.default_rng(cfg["seed"])
        draw = paired_rng.integers(len(subset),size=(cfg["bootstrap_replicates"],len(subset)))
        summary = dict(held_mass_g=held,split=split,model=model,horizon=h,completed_for_bias=k,
                       episodes=len(subset),windows=sum(r["windows"] for r in subset))
        for metric in ("arm_mae_deg","finger_mae_mm"):
            vals = np.array([r[metric] for r in subset])
            low,high = np.quantile(vals[draw].mean(1),[.025,.975])
            summary.update({metric:float(vals.mean()),metric+"_ci95_low":float(low),metric+"_ci95_high":float(high)})
        output.append(summary)
    return output


def run(src, out, manifest, config):
    out.mkdir(parents=True,exist_ok=False)
    cfg = json.loads(config.read_text())
    write_json(out/"registered_config.json",cfg)
    dataset, splits = read_episodes(src,manifest,cfg)
    rows, force_rows, selections = [], [], []
    for held in cfg["heldout_mass_g"]:
        s = splits[str(held)]
        # Do not create any test windows during selection. All models are frozen before their tests.
        for model in cfg["estimators"]:
            for h in cfg["predict_horizons"]:
                sample = {n:forecast_samples(dataset[n],h,model,cfg) for n in s["train"] + s["validation"]}
                selections.append(fit_models(s,sample,cfg,out,f"m{held}_{model}_h{h}"))
        fs = {n:concurrent_force(dataset[n],cfg) for n in s["train"] + s["validation"]}
        selections.append(fit_models(s,fs,cfg,out,f"m{held}_current_Fz"))
    write_json(out/"frozen_checkpoints.json",selections)
    (out/"freeze.sha256").write_text(digest(out/"frozen_checkpoints.json")+"  frozen_checkpoints.json\n")
    print(f"Frozen {len(selections)} validation-selected models. Beginning held-out evaluation.",flush=True)
    for held in cfg["heldout_mass_g"]:
        s = splits[str(held)]
        for model in cfg["estimators"]:
            for h in cfg["predict_horizons"]:
                with np.load(out/f"m{held}_{model}_h{h}.npz") as params:
                    for split in ("seen_test","unseen_test"):
                        for n in s[split]:
                            rows.extend(score_forecasts(held,n,split,dataset[n],model,h,params,cfg))
        with np.load(out/f"m{held}_current_Fz.npz") as params:
            for split in ("seen_test","unseen_test"):
                for n in s[split]:
                    x,y,_ = concurrent_force(dataset[n],cfg)
                    force_rows.append(dict(held_mass_g=held,split=split,episode=n,valid_windows=len(y),
                                           Fz_MAE_N=float(np.abs(y-predict(params,x)).mean()) if len(y) else None))
    write_csv(out/"per_trajectory_response.csv",rows)
    write_csv(out/"per_trajectory_force.csv",force_rows)
    write_csv(out/"summary.csv",aggregate(rows,cfg))
    # A future-sensor poisoning check acts on the functions used for the evaluated samples.
    name = splits[str(cfg["heldout_mass_g"][0])]["unseen_test"][0]
    ep = dataset[name]
    probe = {}
    for h in cfg["predict_horizons"]:
        x,y,t = forecast_samples(ep,h,"history_ridge",cfg)
        row = len(t)//2
        corrupt = {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in ep.items()}
        corrupt["observed"][t[row]:] += 1e4
        corrupt["q"][t[row]:] += 1e4
        x2,y2,_ = forecast_samples(corrupt,h,"history_ridge",cfg)
        assert np.array_equal(x[row],x2[row]) and not np.array_equal(y[row],y2[row])
        probe[str(h)] = dict(episode=name,anchor=int(t[row]),features_identical=True,supervision_changed=True)
    write_json(out/"causal_probe.json",probe)
    print(f"Wrote {len(rows)} forecast and {len(force_rows)} force rows",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("src","out","manifest","config"):
        ap.add_argument("--"+arg,required=True,type=Path)
    run(**vars(ap.parse_args()))
