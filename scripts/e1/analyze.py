"""Analyze the predeclared paired conditions and the held-out seed block."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CONFIG = Path(__file__).resolve().parents[2] / "configs/e1/paired_pushcube.json"
FACTORS = ("mass", "friction", "stiffness", "damping")
COLORS = ("#0072B2", "#D55E00", "#555555")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def cluster_mean_ci(values):
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(1203).choice(values, size=(5000, len(values)), replace=True)
    return [float(values.mean()), *map(float, np.quantile(draws.mean(1), [.025, .975]))]


def score_from_prefix(sequence, mode):
    frames = np.arange(0, 61, 10)
    wrist = sequence["wrist_features"][frames]
    proprio = np.concatenate((sequence["qpos"][frames], sequence["qvel"][frames]), axis=1)
    if mode == "wrist_initial":
        return wrist[0]
    if mode == "wrist_history":
        return wrist.ravel()
    if mode == "proprio_history":
        return proprio.ravel()
    return np.concatenate((wrist.ravel(), proprio.ravel()))


def train_ridge(x, y):
    # The dual form is small: there are only 20 development examples per factor.
    x = np.asarray(x, dtype=float)
    mean = x.mean(0)
    std = x.std(0)
    std[std < 1e-8] = 1.0
    z = (x - mean) / std
    weights = z.T @ np.linalg.solve(z @ z.T + 10 * np.eye(len(x)), y)
    return mean, std, weights


def analyze(cases, output):
    cfg = json.loads(CONFIG.read_text())
    conditions = [row[0] for row in cfg["conditions"] if row[0] != "repeat"]
    candidates = cfg["candidates"]
    dev, test = cfg["development_seeds"], cfg["test_seeds"]
    seeds = dev + test
    expected = {(seed, name, scale) for seed in seeds
                for name, _, _ in cfg["conditions"]
                for scale in ([1] if name == "repeat" else candidates)}
    output.mkdir(parents=True, exist_ok=True)
    rows, curves, sequences = {}, {}, {}
    artifacts = []
    for path in sorted(cases.glob("s*/result.json")):
        row = json.loads(path.read_text())
        key = (row["seed"], row["condition"], row["action_scale"])
        if key in rows:
            raise ValueError(f"duplicate {key}")
        rows[key] = row
        for name in ("complete.mp4", "trajectory.npz", "result.json"):
            item = path.parent / name
            artifacts.append({"case": row["case"], "file": name, "bytes": item.stat().st_size, "sha256": file_hash(item)})
        if key[2] == 1:
            with np.load(path.parent / "trajectory.npz", allow_pickle=False) as data:
                fields = ("qpos", "qvel", "cube_pose", "tcp_pose", "wrist_features",
                          "cube_pixel_count_diagnostic", "true_positive_pixels_diagnostic",
                          "sim_time_s", "wrist_extrinsic_cv")
                sequences[key[:2]] = {f: data[f] for f in fields}
    if set(rows) != expected:
        raise ValueError(f"expected 560 exact cases; missing {sorted(expected-set(rows))[:10]}")
    if len({r["r2_checkpoint_sha256"] for r in rows.values()}) != 1:
        raise ValueError("mixed reference checkpoints")
    for seed in seeds:
        for scale in candidates:
            rows_for_action = [r for (s, _, a), r in rows.items() if (s, a) == (seed, scale)]
            assert len({r["action_sha256_f32"] for r in rows_for_action}) == 1
    scalar_keys = [k for k in next(iter(rows.values())) if k not in ("effective_properties", "nominal_properties")]
    write_csv(output / "cases.csv", [{k: r[k] for k in scalar_keys} for r in rows.values()])
    write_csv(output / "files.csv", artifacts)
    properties = {name: rows[seeds[0], name, 1]["effective_properties"] for name, _, _ in cfg["conditions"]}
    (output / "effective_properties.json").write_text(json.dumps(properties, indent=2) + "\n")

    effects = []
    for name in [x[0] for x in cfg["conditions"]]:
        for seed in seeds:
            base = sequences[seed, "nominal"]
            seq = sequences[seed, name]
            cube = 1000 * np.linalg.norm(seq["cube_pose"][:, :3] - base["cube_pose"][:, :3], axis=1)
            tcp = 1000 * np.linalg.norm(seq["tcp_pose"][:, :3] - base["tcp_pose"][:, :3], axis=1)
            qdiff = np.abs(seq["qpos"][:, :7] - base["qpos"][:, :7])
            if max(cube[0], tcp[0], qdiff[0].max()) > .002:
                raise ValueError("unmatched initial states")
            curves[seed, name] = cube
            true_pixels = seq["cube_pixel_count_diagnostic"].sum()
            detected = np.rint(seq["wrist_features"][:, 0] * (128 ** 2)).sum()
            overlap = seq["true_positive_pixels_diagnostic"].sum()
            effects.append({
                "seed": seed, "condition": name, "cube_peak_delta_mm": float(cube.max()),
                "cube_terminal_delta_mm": float(cube[-1]), "tcp_peak_delta_mm": float(tcp.max()),
                "arm_peak_delta_rad": float(qdiff.max()),
                "rgb_proxy_recall": float(overlap/true_pixels) if true_pixels else None,
                "rgb_proxy_precision": float(overlap/detected) if detected else None,
                "wrist_visible_fraction": rows[seed,name,1]["wrist_visible_fraction"],
                "source_replay_peak_delta_mm": 1000 * rows[seed,name,1]["max_cube_delta_from_source_m"],
            })
    write_csv(output / "paired_effects.csv", effects)

    observation, predictions, coefficients = [], [], {}
    for factor in FACTORS:
        for mode in ("wrist_initial", "wrist_history", "proprio_history", "wrist_plus_proprio"):
            def design(selected):
                return np.array([score_from_prefix(sequences[s, f"{factor}_{lev}"], mode)
                                 for s in selected for lev in ("low", "high")])
            mean, std, weights = train_ridge(design(dev), np.tile([-1., 1.], len(dev)))
            for key, val in (("mean",mean), ("scale",std), ("w",weights)):
                coefficients[f"{factor}_{mode}_{key}"] = val
            scores = (((design(test) - mean) / std) @ weights).reshape(-1, 2)
            per_accuracy = ((scores[:, 0] < 0).astype(float) + (scores[:, 1] >= 0)) / 2
            order = (scores[:, 1] > scores[:, 0]).astype(float) + .5 * np.isclose(
                scores[:, 1], scores[:, 0], rtol=0, atol=1e-12)
            # Label ties (especially the identical reset views) contribute exactly 1/2.
            order = np.where(np.abs(scores[:, 1] - scores[:, 0]) <= 1e-12, .5, order)
            accuracy, lower, upper = cluster_mean_ci(per_accuracy)
            ordering, lo_order, hi_order = cluster_mean_ci(order)
            observation.append({"factor": factor, "input": mode, "n_test_seed_pairs": len(test),
                                "balanced_accuracy": accuracy, "bootstrap_lo": lower, "bootstrap_hi": upper,
                                "paired_order_accuracy": ordering, "paired_order_lo": lo_order,
                                "paired_order_hi": hi_order})
            for seed, pair in zip(test, scores):
                predictions.append({"seed": seed, "factor": factor, "input": mode,
                                    "low_score": float(pair[0]), "high_score": float(pair[1])})
    write_csv(output / "wrist_heldout.csv", observation)
    write_csv(output / "wrist_predictions.csv", predictions)
    np.savez_compressed(output / "ridge_coefficients.npz", **coefficients)

    def select(control_conditions):
        return min(candidates, key=lambda a: np.mean([rows[s, name, a]["end_distance_m"]
                          for name in control_conditions for s in dev]))

    pooled = select(conditions)
    chosen = {name: select([name]) for name in conditions}
    control = []
    for s in test:
        for name in conditions:
            base, common, known = [rows[s,name,a] for a in (1, pooled, chosen[name])]
            control.append({"seed": s, "condition": name, "pooled_choice": pooled,
                            "known_condition_choice": chosen[name],
                            "base_distance_mm": 1000*base["end_distance_m"],
                            "pooled_distance_mm": 1000*common["end_distance_m"],
                            "known_condition_distance_mm": 1000*known["end_distance_m"],
                            "condition_benefit_over_pooled_mm": 1000*(common["end_distance_m"]-known["end_distance_m"]),
                            "base_success": base["success_at_end"], "pooled_success": common["success_at_end"],
                            "known_condition_success": known["success_at_end"]})
    write_csv(output / "control_heldout.csv", control)
    paired_mean_by_seed = [np.mean([r["condition_benefit_over_pooled_mm"] for r in control
                                   if r["seed"] == s]) for s in test]
    summary = {
        "cases": len(rows), "steps": sum(r["action_steps"] for r in rows.values()),
        "reference_checkpoint_sha256": next(iter(rows.values()))["r2_checkpoint_sha256"],
        "test_seeds": test, "choices_development_only": chosen, "pooled_choice": pooled,
        "mean_condition_benefit_mm_ci95": cluster_mean_ci(paired_mean_by_seed),
        "heldout_base_pooled_known_success_counts":
            [sum(r[k] for r in control) for k in ("base_success","pooled_success","known_condition_success")],
        "num_seed_condition_test_pairs": len(control),
        "candidate_execution_cost_steps_per_development_condition": 100 * len(dev) * len(candidates),
        "selected_execution_cost_steps_per_test_case": 100,
        "physical_median_of_max_cube_delta_mm_over_test_seeds":
            {name: float(np.median([curves[s,name].max() for s in test])) for name,_,_ in cfg["conditions"]},
        "physical_max_nominal_repeat_delta_mm": float(max(curves[s,"repeat"].max() for s in seeds)),
        "formal_reference_vs_e1_nominal_max_cube_delta_mm": max(
            r["source_replay_peak_delta_mm"] for r in effects if r["condition"] == "nominal"),
        "videos_index": "files.csv", "n_videos": len(rows), "physical_arm_episodes": 0,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (output / "curves.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed","condition","step","paired_cube_delta_mm"])
        for (seed, cond), curve in curves.items():
            writer.writerows((seed,cond,n,float(v)) for n,v in enumerate(curve))
    make_plot(curves, test, output)


def make_plot(curves, seeds, output):
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, layout="constrained")
        for ax, factor in zip(axes.flat, FACTORS):
            for name, color, style, label in ((f"{factor}_low",COLORS[0],"-","Lower"),
                                              (f"{factor}_high",COLORS[1],"--","Higher"),
                                              ("repeat",COLORS[2],":","Nominal repeat")):
                data = np.array([curves[s,name] for s in seeds])
                lo, mid, hi = np.quantile(data, [.25,.5,.75], axis=0)
                ax.fill_between(np.arange(len(mid)), lo, hi, color=color, alpha=.12, linewidth=0)
                ax.plot(mid, style, color=color, lw=1.5, label=label)
            ax.set_title(factor.capitalize(), loc="left", fontsize=9)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#dddddd", lw=.5)
        fig.supylabel("Cube displacement from nominal (mm)", fontsize=9)
        fig.supxlabel("Control step", fontsize=9)
        axes[0,0].legend(frameon=False, fontsize=7)
        fig.savefig(output / "paired_response.png", dpi=220)
        fig.savefig(output / "paired_response.svg")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.cases, args.output)
