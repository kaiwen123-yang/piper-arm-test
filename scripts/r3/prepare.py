"""Materialize named RLDS fields, verify the action alias, and split complete collection sites."""
import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from records import episodes


def numeric(features, key, width):
    return np.asarray(features["steps/"+key].float_list.value, dtype=np.float32).reshape(-1,width)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def encode_pose(pose, gripper):
    rotation = Rotation.from_euler("xyz", pose[:,3:6]).as_matrix()[:,:2,:].reshape(-1,6)
    return np.column_stack((pose[:,:3],rotation,gripper)).astype(np.float32)


def read_rgb(sequence, side):
    result = np.empty((len(sequence),side,side,3),np.uint8)
    for i, blob in enumerate(sequence):
        with Image.open(io.BytesIO(blob)) as image:
            if image.size != (320,180) or image.mode != "RGB":
                raise ValueError(f"unexpected source image {image.size} {image.mode}")
            result[i] = np.array(image.resize((side,side),Image.Resampling.BILINEAR))
    return result


def assign_groups(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["lab"]].append(row)
    counts = {key:np.array([len(group),sum(row["eligible"] for row in group)],float) for key,group in groups.items()}
    total = np.sum(list(counts.values()),axis=0)
    desired = np.outer([.7,.15,.15],total)
    assigned = np.zeros_like(desired)
    for lab in sorted(groups,key=lambda key:(-counts[key][0], sha(f"{seed}:{key}".encode()))):
        losses = []
        for choice in range(3):
            candidate = assigned.copy()
            candidate[choice] += counts[lab]
            losses.append(np.square((candidate-desired)/total).sum())
        idx=int(np.argmin(losses))
        assigned[idx] += counts[lab]
        for row in groups[lab]:
            row["split"] = ["train","validation","test"][idx]
    if np.any(assigned==0):
        raise ValueError(f"one split lacks eligible episodes: {assigned}")
    return assigned


def prepare(source, dest, output, config):
    dest.mkdir(parents=True,exist_ok=True)
    rows = []
    camera_map={"wrist_rgb":("wrist_image_left",64),"external_1_rgb":("exterior_image_1_left",128),"external_2_rgb":("exterior_image_2_left",128)}
    for shard in sorted(source.glob("*of-00031")):
        for index,(features,payload) in enumerate(episodes(shard)):
            raw_path=Path(features["episode_metadata/file_path"].bytes_list.value[0].decode())
            lab, outcome, day, session = raw_path.parts[-5:-1]
            ep=sha("/".join((lab,outcome,day,session)).encode())[:16]
            p=dest/ep
            p.mkdir(exist_ok=True)
            commands=numeric(features,"action_dict/cartesian_position",6)
            states=numeric(features,"observation/cartesian_position",6)
            command_grip=numeric(features,"action_dict/gripper_position",1)
            state_grip=numeric(features,"observation/gripper_position",1)
            action=numeric(features,"action",7)
            joint_vel=numeric(features,"action_dict/joint_velocity",7)
            cart_vel=numeric(features,"action_dict/cartesian_velocity",6)
            n=len(commands)
            labels=features["steps/language_instruction"].bytes_list.value
            labeled=bool(any(x.strip() for x in labels))
            if any(len(v)!=n for v in [states,command_grip,state_grip,action,labels]):
                raise ValueError(f"misaligned required fields: {ep}")
            scalars=np.column_stack((commands,command_grip,states,state_grip))
            if not np.isfinite(scalars).all():
                raise ValueError(f"nonfinite required fields: {ep}")
            for key in ("is_first","is_last"):
                marked=np.flatnonzero(features["steps/"+key].int64_list.value)
                if marked.tolist()!=([0] if key=="is_first" else [n-1]):
                    raise ValueError(f"invalid {key}: {ep}")
            row={"episode_id":ep,"lab":lab,"acquisition_day":day,"outcome_from_path":outcome,"success":outcome=="success","language_present":labeled,"eligible":outcome=="success" and labeled,"frames":n,"shard":shard.name,"record_index":index,"record_sha256":sha(payload),"numeric_fingerprint":sha(np.round(scalars.astype(np.float64),4).astype("<f4").tobytes()),"missing_scalar_values":0,"flat_minus_abs_max":float(abs(action-np.column_stack((commands,command_grip))).max()),"flat6_minus_cart_velocity_max":float(abs(action[:,:6]-cart_vel).max()),"flat6_minus_joint_velocity6_max":float(abs(action[:,:6]-joint_vel[:,:6]).max())}
            np.save(p/"action.npy",encode_pose(commands,command_grip))
            np.save(p/"state.npy",encode_pose(states,state_grip))
            np.save(p/"raw_state.npy",np.column_stack((states,state_grip)).astype(np.float32))
            (p/"language.json").write_text(json.dumps([x.decode() for x in labels]))
            for key,(feature,side) in camera_map.items():
                blobs=features["steps/observation/"+feature].bytes_list.value
                if len(blobs)!=n or any(not item for item in blobs):
                    raise ValueError(f"missing frames {ep} {key}")
                np.save(p/(key+".npy"),read_rgb(blobs,side))
            rows.append(row)
            print(f"{len(rows)} {lab} {ep} {n}",flush=True)
    metadata=json.loads((source/"dataset_info.json").read_text())
    if Counter(row["shard"] for row in rows)!=dict(zip(sorted({row["shard"] for row in rows}),map(int,metadata["splits"][0]["shardLengths"]))):
        raise ValueError("shard record counts differ from source")
    for key in ("episode_id","numeric_fingerprint","record_sha256"):
        if len({r[key] for r in rows})!=len(rows):
            raise ValueError(f"duplicate {key} must be grouped before split")
    groups=assign_groups(rows,config["seed"])
    out={"dataset":"r2d2_faceblur","version":metadata["version"],"storage_prefix":"gs://gresearch/robotics/droid_100/1.0.0","data_origin":"public_recording","source_split":"train","feature_schema_sha256":sha((source/"features.json").read_bytes()),"camera_map":{k:{"source":"steps/observation/"+v[0],"source_shape":[180,320,3],"cached_shape":[v[1],v[1],3],"dtype":"uint8","mode":"RGB","resize":"PIL bilinear"} for k,v in camera_map.items()},"episode_count":len(rows),"frames":sum(r["frames"] for r in rows),"split_counts_all_and_eligible":groups.astype(int).tolist(),"rows":rows}
    output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:out[k] for k in ("episode_count","frames","split_counts_all_and_eligible")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("source","dest","output","config"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    prepare(a.source,a.dest,a.output,json.loads(a.config.read_text()))
