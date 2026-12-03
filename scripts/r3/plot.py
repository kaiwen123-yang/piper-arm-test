"""Render episode-level metrics from the committed raw result tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figure(folder):
    response=json.loads((folder/"response_check.json").read_text())["episodes"]
    test=json.loads((folder/"wrist-response/test.json").read_text())["episodes"]
    hold={row["episode_id"]:1000*row["hold_translation_l2_m"] for row in test}
    by_ep={r["episode_id"]:r for r in response}
    values=np.array([[hold[ep],1000*r["last_command_l2_m"],1000*r["state_model_l2_m"],1000*r["wrist_model_l2_m"]] for ep,r in sorted(by_ep.items())])
    palette=["#777777","#b76b00","#0072b2","#00845c"]
    labels=["Hold\nposition","Last\ncommand","State +\ncommands","Wrist, state\n+ commands"]
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.25),width_ratios=[1.45,1],layout="constrained")
    x=np.arange(4)
    ax=axes[0]
    for row in values:
        ax.plot(x,row,color="#cad2d8",linewidth=.65,alpha=.85,zorder=0)
    for i,mark in enumerate(("o","^","s","D")):
        ax.scatter(np.full(len(values),i),values[:,i],s=15,c=palette[i],marker=mark,alpha=.82,edgecolor="white",linewidth=.3)
        ax.plot([i-.18,i+.18],[values[:,i].mean()]*2,color="black",linewidth=1.9)
    ax.set_xticks(x,labels)
    ax.set_title("(a) Eight recorded future setpoints",loc="left",fontsize=10)
    ax.set_ylabel("Mean 3D end-effector error (mm)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y",color="#e3e7e9",linewidth=.5)
    ax=axes[1]
    state=values[:,2]; wrist=values[:,3]
    limit=float(np.ceil(max(state.max(),wrist.max())+1))
    ax.plot([0,limit],[0,limit],color="#5f6971",linewidth=.9,linestyle="--",zorder=0)
    ax.scatter(state,wrist,s=28,c=palette[3],edgecolors="white",linewidths=.5)
    ax.set(xlim=(0,limit),ylim=(0,limit),aspect="equal",xlabel="State + commands (mm)",ylabel="Wrist, state + commands (mm)")
    ax.set_title("(b) Paired held-out episodes",loc="left",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(folder/("heldout_response."+ext),dpi=300,facecolor="white")
    plt.close(fig)
    refs=json.loads((folder/"command1_references.json").read_text())["episodes"]
    state_rows=json.loads((folder/"state-command1/test.json").read_text())["episodes"]
    wrist_rows=json.loads((folder/"wrist-command1/test.json").read_text())["episodes"]
    state1={r["episode_id"]:r["translation_l2_m"] for r in state_rows}
    wrist1={r["episode_id"]:r["translation_l2_m"] for r in wrist_rows}
    vals=1000*np.array([[r["hold_l2_m"],r["command_l2_m"],r["affine_l2_m"],state1[r["episode_id"]],wrist1[r["episode_id"]]] for r in refs])
    labels=["Hold\nposition","Use current\nsetpoint","Affine\nresponse","State\nnetwork","Wrist + state\nnetwork"]
    fig,ax=plt.subplots(figsize=(6.25,3.25),layout="constrained")
    for row in vals:
        ax.plot(range(5),row,"-",color="#c8cfd5",linewidth=.65,zorder=0)
    for i,(color,marker) in enumerate(zip(["#777777","#b76b00","#6d4987","#0072b2","#00845c"],["o","^","v","s","D"])):
        ax.scatter(np.full(len(vals),i),vals[:,i],s=17,c=color,marker=marker,edgecolors="white",linewidths=.3)
        ax.plot([i-.16,i+.16],[vals[:,i].mean()]*2,color="#191919",linewidth=2)
    ax.set_xticks(range(5),labels)
    ax.set_yscale("log")
    ax.set_yticks([.5,1,2,5,10,20],["0.5","1","2","5","10","20"])
    ax.set_ylabel("Next-step 3D error (mm, log scale)")
    ax.set_title("One command available at the decision time",loc="left",fontsize=10)
    ax.grid(axis="y",color="#e2e6ea",linewidth=.6,which="major")
    for ext in ("png","pdf"):
        fig.savefig(folder/("prospective_command."+ext),dpi=300,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);figure(p.parse_args().folder)
