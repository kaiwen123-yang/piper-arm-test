"""Export every official TensorBoard scalar and a compact loss/test table without resampling events."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event

TAGS = {
    "Loss/Train_Total":"train_total",
    "Loss/Train_Arm":"train_arm",
    "Loss/Train_Grip":"train_grip",
    "Loss/Train_Force":"train_force",
    "Loss/Train_Gate":"train_gate",
    "Loss/Val_Total":"validation_total",
    "Loss/Val_Arm":"validation_arm",
    "Loss/Val_Grip":"validation_grip",
    "Loss/Val_Force":"validation_force",
    "Test/J1_deg":"test_j1_deg",
    "Test/J2_deg":"test_j2_deg",
    "Test/J3_deg":"test_j3_deg",
    "Test/J4_deg":"test_j4_deg",
    "Test/Grip_mm":"test_finger_mm",
    "Test/Max_deg":"test_max_joint_deg",
}


def export(run, out, through):
    out.mkdir(parents=True,exist_ok=False)
    event_files = list((run/"outputs/logs_pick_place").glob("run_*/events.out.tfevents.*"))
    if len(event_files) != 1:
        raise ValueError(f"Expected one uninterrupted training file, found {len(event_files)}")
    file = event_files[0]
    table = {}
    n_values = 0
    with gzip.open(out/"all_scalars.csv.gz","wt",newline="") as stream:
        raw = csv.writer(stream)
        raw.writerow(["official_epoch_zero_based","unix_time_s","tag","value"])
        for record in RawEventFileLoader(str(file)).Load():
            event = Event.FromString(record)
            if through is not None and event.step > through:
                break
            for value in event.summary.value:
                if not value.HasField("simple_value"):
                    continue
                raw.writerow([event.step,event.wall_time,value.tag,value.simple_value])
                n_values += 1
                if value.tag in TAGS:
                    row = table.setdefault(event.step,{"epoch":event.step,"unix_time_s":event.wall_time})
                    row[TAGS[value.tag]] = value.simple_value
    if not table or (through is not None and max(table) != through):
        raise ValueError(f"Requested step {through} is unavailable at end of event stream")
    with gzip.open(out/"training_curve.csv.gz","wt",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=["epoch","unix_time_s",*TAGS.values()])
        writer.writeheader()
        writer.writerows(table[k] for k in sorted(table))
    first,last = min(table),max(table)
    log = next((run/"outputs/logs_pick_place").glob("run_*/log.txt"))
    if through is not None:
        stopped, exit_code = None,None
    else:
        log_body = log.read_text(errors="replace")
        stopped = "EARLY STOPPING: Target reached!" in log_body
        exit_code = int((run/"exit_code").read_text()) if (run/"exit_code").exists() else None
    info=dict(first_epoch=first,last_epoch=last,logged_update_rows=len(table),raw_scalar_count=n_values,
              first_unix_s=table[first]["unix_time_s"],last_unix_s=table[last]["unix_time_s"],
              last_epoch_metrics=table[last],first_epoch_metrics=table[first],
              official_early_stop=stopped,exit_code=exit_code,
              selection_checkpoints="test-selected, validation-selected and final evaluated in independent directories after training exits",
              skipped_update_counter=None,skipped_update_note="Original trainer uses Optax apply_if_finite but does not export a per-step accepted/skipped counter; epoch counts the attempted optimization iteration.")
    (out/"training_evidence.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--through",type=int)
    export(**vars(p.parse_args()))
