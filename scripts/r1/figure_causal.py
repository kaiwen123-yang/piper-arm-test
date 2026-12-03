"""Plot within-trajectory error differences for the pre-registered response comparisons."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    directory = root / "reports/r1/causal"
    with (directory / "per_trajectory_response.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    measures = [("arm_mae_deg","Arm MAE difference (deg)"),("finger_mae_mm","Finger MAE difference (mm)")]
    conditions = [(300,"#0072B2","o"),(500,"#CC681D","s")]
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"axes.labelsize":9})
    fig, axes = plt.subplots(1,2,figsize=(7,3.3),layout="constrained")
    effects = []
    for ax,(metric,label) in zip(axes,measures):
        ax.axhline(0,color="#6f7377",linewidth=.8,linestyle="--")
        for j,(mass,color,marker) in enumerate(conditions):
            for col,h in enumerate([1,8,32]):
                subset = [r for r in rows if r["held_mass_g"] == str(mass) and r["horizon"] == str(h) and r["split"] == "unseen_test"]
                values = {model:{r["episode"]:float(r[metric]) for r in subset if r["model"] == model} for model in ("fixed_ridge","history_ridge")}
                assert set(values["fixed_ridge"]) == set(values["history_ridge"]) and len(values["fixed_ridge"]) == 10
                paired = np.array([values["history_ridge"][n]-values["fixed_ridge"][n] for n in sorted(values["fixed_ridge"])])
                rng = np.random.default_rng(20261203)
                boot = paired[rng.integers(0,len(paired),(2000,len(paired)))].mean(1)
                low,high = np.quantile(boot,[.025,.975])
                x = col + (j-.5)*.32
                ax.scatter(x+np.linspace(-.045,.045,len(paired)),paired,facecolor=color,edgecolors="none",s=10,alpha=.30)
                mean = paired.mean()
                ax.errorbar(x,mean,yerr=[[mean-low],[high-mean]],color=color,fmt=marker,markersize=5,capsize=3,
                            label=f"{mass} g held out" if col == 0 else None)
                effects.append(dict(measure=metric,held_mass_g=mass,horizon=h,episodes=len(paired),
                                    mean_paired_history_minus_fixed=mean,ci95_low=low,ci95_high=high))
        ax.set_xticks([0,1,2],["1","8","32"])
        ax.set_xlabel("Forecast horizon (commands)")
        ax.set_ylabel(label)
        ax.set_xlim(-.45,2.45)
        ax.grid(axis="y",alpha=.12)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=2,frameon=False)
    fig.savefig(directory/"paired_error.png",dpi=240)
    fig.savefig(directory/"paired_error.pdf")
    with (directory/"paired_effects.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=effects[0])
        writer.writeheader()
        writer.writerows(effects)


if __name__ == "__main__":
    main()
