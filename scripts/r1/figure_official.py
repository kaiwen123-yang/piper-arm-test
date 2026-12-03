"""Plot official from-scratch telemetry-conditioned training and complete test replays."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(curve, released, out):
    with gzip.open(curve,"rt",newline="") as stream:
        rows = list(csv.DictReader(stream))
    original = json.loads(released.read_text())["AVERAGE"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(1,3,figsize=(10,3.25),layout="constrained")
    x = np.array([int(row["epoch"]) for row in rows])
    total = np.array([float(row["train_total"]) for row in rows])
    width = min(101,max(1,len(total)//20))
    # The raw table preserves all steps, including values outside the positive log scale.
    axes[0].plot(x,total,color="#6089A4",alpha=.23,linewidth=.5,label="Training batch")
    if len(total) >= width:
        axes[0].plot(x[width-1:],np.convolve(total,np.ones(width)/width,mode="valid"),color="#176B91",label=f"Mean of {width} batches")
    val = [(int(row["epoch"]),float(row["validation_total"])) for row in rows if row["validation_total"]]
    if val:
        vx,vy=zip(*val)
        axes[0].plot(vx,vy,color="#AC6338",alpha=.75,linewidth=.7,label="Validation batch")
    axes[0].set_ylabel("Official weighted loss")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False,fontsize=7)
    test = [row for row in rows if row["test_j1_deg"]]
    tx = [int(r["epoch"]) for r in test]
    for ax,label,key in ((axes[1],"Arm MAE (deg)","arm"),(axes[2],"Finger MAE (mm)","finger")):
        if key=="arm":
            y = [np.mean([float(r[f"test_j{i}_deg"]) for i in range(1,5)]) for r in test]
            baseline = np.mean([original[f"J{i}"] for i in range(1,5)])
        else:
            y = [float(r["test_finger_mm"]) for r in test]
            baseline = original["J5"]
        ax.plot(tx,y,marker="o" if len(test)<40 else None,color="#176B91",linewidth=1,markersize=3,label="Scratch checkpoint")
        ax.axhline(baseline,color="#9E572D",linestyle="--",linewidth=1,label="Published weights")
        ax.set_ylabel(label)
        ax.legend(frameon=False,fontsize=7)
    for ax in axes:
        ax.set_xlabel("Official iteration (zero-based)")
        ax.grid(axis="y",alpha=.15)
    fig.savefig(out,dpi=210)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    for name in ("curve","released","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    draw(**vars(ap.parse_args()))
