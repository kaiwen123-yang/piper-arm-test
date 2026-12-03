"""Read verified, locally owned OMX weights and record the actual public restore payload."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import jax
import numpy as np


def inspect_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Checkpoint byte digest disagrees with verified receipt")
    with path.open("rb") as stream:
        saved=pickle.load(stream)
    stats={}
    for key,value in saved.items():
        leaves = jax.tree_util.tree_leaves(value)
        stats[key]=dict(leaves=len(leaves),scalar_elements=sum(np.asarray(v).size for v in leaves),
                        all_finite=all(np.isfinite(np.asarray(v)).all() for v in leaves))
    # Convert NumPy booleans to ordinary JSON booleans.
    for row in stats.values():
        row["all_finite"]=bool(row["all_finite"])
    return dict(sha256=expected,bytes=path.stat().st_size,top_level_keys=sorted(saved),trees=stats,
                feature_shape=list(np.asarray(saved["feature_mean"]).shape),
                optimizer_saved="opt_state" in saved,prng_saved="rng" in saved,iteration_saved="epoch" in saved)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    root=args.root
    released=inspect_file(root/"data/r1/weights/omx_pick_place.pkl","ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd")
    progress=root/"runs/r1/scratch_e00500"
    receipt=json.loads((progress/"checkpoint_receipt.json").read_text())
    intermediate=inspect_file(progress/receipt["model"],receipt["sha256"])
    args.out.write_text(json.dumps(dict(published=released,scratch_epoch500=intermediate),indent=2)+"\n")
