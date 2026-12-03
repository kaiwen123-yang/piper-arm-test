"""Summarize raw control timing and match an actual debug trajectory to its raw source."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from prepare import numeric,sha
from records import episodes


def dist(x):
    return {name:float(y) for name,y in zip(("min","median","p95","max"),np.percentile(x,[0,50,95,100]))}


def audit(data):
    rows=[]
    for path in sorted(data.glob("droid_raw/**/*.h5")):
        lab,outcome,day,session=path.parts[-5:-1]
        id_=sha("/".join((lab,outcome,day,session)).encode())[:16]
        meta=json.loads(next(path.parent.glob("*.json")).read_text())
        with h5py.File(path) as h:
            command=h["action/cartesian_position"][:]
            observed=h["observation/robot_state/cartesian_position"][:]
            start=h["observation/timestamp/control/step_start"][:]
            control=h["observation/timestamp/control/control_start"][:]
            read=h["observation/timestamp/robot_state/read_end"][:]
            now=h["observation/timestamp/control/policy_start"][:]
            cams={}
            for prefix,role in (("wrist","wrist"),("ext1","exterior_1"),("ext2","exterior_2")):
                serial=str(meta[prefix+"_cam_serial"])
                cam=h["observation/timestamp/cameras"]
                got=cam[serial+"_frame_received"][:]
                capture=cam[serial+"_estimated_capture"][:]
                cams[role]={"camera_type_values":np.unique(h["observation/camera_type/"+serial][:]).tolist(),"matched_extrinsics_field":serial+"_left" in h["observation/camera_extrinsics"],"gripper_offset_field":serial+"_left_gripper_offset" in h["observation/camera_extrinsics"],"control_minus_frame_received_ms":dist(control-got),"frame_received_minus_estimated_capture_ms":dist(got-capture),"frame_available_after_policy_start_count":int(np.sum(got>now))}
            r={"episode_id":id_,"lab":lab,"outcome_from_path":outcome,"metadata_success":bool(meta["success"]),"hdf5_success":bool(h.attrs["success"]),"raw_frames":len(start),"skip_action_frames":int(np.count_nonzero(h["observation/timestamp/skip_action"][:])),"step_start_delta_ms":dist(np.diff(start)),"control_minus_robot_read_end_ms":dist(control-read),"robot_read_ends_after_policy_start_count":int((read>now).sum()),"command_minus_measured_xyz_l2_m":dist(np.linalg.norm(command[:,:3]-observed[:,:3],axis=1)),"cameras":cams,"telemetry_fields_present":[field for field in ("joint_torques_computed","joint_positions","joint_velocities") if field in h["observation/robot_state"]],"actuator_execution_ack_time":None}
            if lab=="RAIL":
                rec,_=next(episodes(min((data/"droid_100/1.0.0").glob("*of-00031"))))
                original=rec["episode_metadata/file_path"].bytes_list.value[0].decode()
                if not original.endswith("/"+"/".join((lab,outcome,day,session,"trajectory.h5"))): raise ValueError("unmatched episode")
                checks={}
                for key,raw,width in (("action_dict/cartesian_position","action/cartesian_position",6),("action_dict/cartesian_velocity","action/cartesian_velocity",6),("action_dict/gripper_position","action/gripper_position",1),("observation/cartesian_position","observation/robot_state/cartesian_position",6),("observation/gripper_position","observation/robot_state/gripper_position",1)):
                    v=numeric(rec,key,width)
                    w=h[raw][:].reshape(-1,width)
                    checks[key]={"raw":raw,"rlds_frames":len(v),"raw_frames":len(w),"absolute_error_max_same_index":float(np.abs(v-w[:len(v)]).max()),"absolute_error_max_raw_one_later":float(np.abs(v-w[1:len(v)+1]).max())}
                r["rlds_alignment"]=checks
            rows.append(r)
    return rows


if __name__=="__main__":
    Path(sys.argv[2]).write_text(json.dumps(audit(Path(sys.argv[1])),indent=2)+"\n")
