"""Execute the frozen DROID TensorFlow transforms and Octo chunking on a true episode."""
import argparse
import ast
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES","")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","1")
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from prepare import encode_pose, numeric
from records import episodes


def run(data, upstream, manifest):
    sys.path.insert(0,str(upstream/"droid_policy"))
    from robomimic.utils import rlds_utils as official
    data_dir=data/"droid_100/1.0.0"
    builder=tfds.builder_from_directory(str(data_dir))
    real=next(iter(builder.as_dataset(split="train",shuffle_files=False)))
    step=next(iter(real["steps"]))
    tfds_shapes={k:list(v.shape) for k,v in step["observation"].items()}
    shard=min(data_dir.glob("*of-00031"))
    rec,_=next(episodes(shard))
    features=rec["episode_metadata/file_path"].bytes_list.value[0]
    if real["episode_metadata"]["file_path"].numpy()!=features:
        raise ValueError("unexpected TFDS shard order")
    cmd=numeric(rec,"action_dict/cartesian_position",6);grip=numeric(rec,"action_dict/gripper_position",1)
    out=official.droid_dataset_transform({"action_dict":{"cartesian_position":tf.constant(cmd),"gripper_position":tf.constant(grip)}})["action"]
    research=encode_pose(cmd,grip)
    err=float(np.abs(out.numpy()-research).max())
    if err>2e-6:
        raise ValueError(f"wrist conversion mismatch {err}")
    # Execute only the pinned pure TF chunk function. This source subset avoids installing unrelated Octo trainers.
    path=upstream/"droid_octo-source/octo/data/traj_transforms.py"
    src=path.read_bytes(); blob=hashlib.sha1(f"blob {len(src)}\0".encode()+src).hexdigest()
    if blob!="9582aae16d7f821b08ddc3b476a9ade77b9f9cb0":
        raise ValueError("unlocked Octo chunk function")
    node=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=="chunk_act_obs")
    ns={"tf":tf,"logging":logging};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
    state=tf.constant(np.column_stack((numeric(rec,"observation/cartesian_position",6),numeric(rec,"observation/gripper_position",1))))
    camera={}
    for side,field in (("image_primary","exterior_image_1_left"),("image_secondary","exterior_image_2_left")):
        camera[side]=tf.stack([tf.io.decode_jpeg(x,channels=3) for x in rec["steps/observation/"+field].bytes_list.value])
    n=len(cmd)
    traj={"observation":{"timestep":tf.range(n),"proprio":state,**camera},"action":out,"task":{},"absolute_action_mask":tf.ones((n,10),dtype=tf.bool)}
    chunk=ns["chunk_act_obs"](traj,window_size=2,future_action_window_size=15)
    indices={}
    for t in (0,8,n-1):
        example={"observation":{k:v[t] for k,v in chunk["observation"].items()},"task":{"language_instruction":tf.constant(rec["steps/language_instruction"].bytes_list.value[t])},"action":chunk["action"][t]}
        mapped=official.robomimic_transform(example)
        expected=np.clip(np.arange(t,t+16),0,n-1)
        if not np.allclose(mapped["actions"].numpy(),out.numpy()[expected],atol=1e-7):raise ValueError("action window differs")
        indices[str(t)]={"observation_indices":chunk["observation"]["timestep"][t].numpy().tolist(),"observation_valid":chunk["observation"]["pad_mask"][t].numpy().tolist(),"mapped_action_indices":expected.tolist(),"rgb_output_keys":[k for k in mapped["obs"] if k.startswith("camera/")],"rgb_min_max":[float(tf.reduce_min(mapped["obs"]["camera/image/varied_camera_1_left_image"])),float(tf.reduce_max(mapped["obs"]["camera/image/varied_camera_1_left_image"]))]}
    rows=json.loads(manifest.read_text())["rows"]
    kept=0
    for r in rows:
        path=f"/public/{r['lab']}/{r['outcome_from_path']}/{r['episode_id']}/trajectory.h5"
        match=bool(official.filter_success({"traj_metadata":{"episode_metadata":{"file_path":tf.constant([path])}}}))
        if match!=r["success"]:raise ValueError("official path predicate differs")
        kept+=int(match)
    return {"tfds_builder":builder.name,"tfds_version":str(builder.version),"tfds_split_records":builder.info.splits["train"].num_examples,"tfds_first_observation_shapes":tfds_shapes,"official_module_file_sha256":hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),"octo_chunk_git_blob":blob,"actual_trajectory_length":n,"real_official_first_path_success":bool(official.filter_success({"traj_metadata":{"episode_metadata":{"file_path":[tf.constant(features)]}}})),"absolute_action_conversion_max_error_vs_official":err,"command_dim":int(out.shape[1]),"official_mapped_cameras":official.DROID_TO_RLDS_OBS_KEY_MAP,"windows":indices,"official_success_filter_matches":kept,"eligible_after_language_filter":sum(r["eligible"] for r in rows),"tensorflow":tf.__version__,"tfds":tfds.__version__,"clock_timestamps_in_rlds":False,"time_alignment_scope":"TFDS loader and native transforms on first episode; predicate applied to release-identical public path segments for each of 100 audited records."}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("data","upstream","manifest","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.upstream,a.manifest),indent=2)+"\n")
