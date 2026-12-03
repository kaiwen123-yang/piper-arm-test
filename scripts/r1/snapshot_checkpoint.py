"""Copy an already-written upstream periodic checkpoint without stopping its writer."""
import argparse
import hashlib
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path


def saved_epoch(log):
    saved = re.findall(r"\[Epoch (\d+)\] Last checkpoint saved", log.read_text(errors="replace"))
    return int(saved[-1]) if saved else -1


def snapshot(training, epoch, output):
    log = next((training/"outputs/logs_pick_place").glob("run_*/log.txt"))
    checkpoint = training/"outputs/pick_place_params_last.pkl"
    while saved_epoch(log) < epoch:
        if (training/"exit_code").exists():
            raise RuntimeError("Training exited before requested periodic checkpoint")
        time.sleep(5)
    if saved_epoch(log) != epoch:
        raise RuntimeError("This periodic checkpoint has already been superseded")
    output.mkdir(parents=True,exist_ok=False)
    dst = output/f"omx_official_scratch_epoch{epoch:06d}.pkl"
    info = checkpoint.stat()
    shutil.copyfile(checkpoint,dst)
    after = checkpoint.stat()
    if saved_epoch(log) != epoch or (info.st_size,info.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise RuntimeError("Checkpoint changed while copying")
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=sha:
        raise RuntimeError("Snapshot checksum mismatch")
    receipt = dict(epoch_zero_based=epoch,budget_status="intermediate",model=dst.name,bytes=info.st_size,
                   sha256=sha,observed_at=datetime.now().astimezone().isoformat(),
                   selection="predetermined periodic last, independent of score",restoration="weights and normalization; no exact optimizer/RNG/epoch resume")
    (output/"checkpoint_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--training",type=Path,required=True)
    p.add_argument("--epoch",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    snapshot(**vars(p.parse_args()))
