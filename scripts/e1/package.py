"""Verify and package paired runs and select complete examples for the report."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_case(folder):
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        assert data["action"].shape == (100, 4) and data["cube_pose"].shape == (101, 7)
        for key in data.files:
            if not np.isfinite(data[key]).all():
                raise ValueError(f"{folder.name}: non-finite {key}")
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=nb_frames,width,height,r_frame_rate", "-of", "json", str(folder / "complete.mp4")],
        text=True
    )
    stream, = json.loads(out)["streams"]
    assert int(stream["nb_frames"]) == 101 and stream["r_frame_rate"] == "20/1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("publish", type=Path)
    args = parser.parse_args()
    analysis = args.run / "analysis"
    summary = json.loads((analysis / "summary.json").read_text())
    records = sorted((args.run / "cases").glob("s*/result.json"))
    assert len(records) == summary["cases"] == 560
    args.assets.mkdir(parents=True, exist_ok=True)
    args.publish.mkdir(parents=True, exist_ok=True)
    asset = args.assets / "e1-paired-episodes.tar.gz"
    if asset.exists():
        raise FileExistsError(asset)
    temp = asset.with_name(asset.name + ".partial")
    examples = {}
    with tarfile.open(temp, "w:gz", compresslevel=1) as archive:
        for record in records:
            row = json.loads(record.read_text())
            verify_case(record.parent)
            for filename in ["result.json", "trajectory.npz", "complete.mp4"]:
                local = record.parent / filename
                archive.add(local, arcname=f"cases/{row['case']}/{filename}", recursive=False)
            if row["seed"] in summary["test_seeds"] and row["action_scale"] == 1 and row["condition"] != "repeat":
                category = "terminal_success" if row["success_at_end"] else "terminal_failure"
                if category not in examples:
                    example_dir = args.publish / "examples"
                    example_dir.mkdir(exist_ok=True)
                    name = f"{category}-{row['case']}.mp4"
                    shutil.copyfile(record.parent / "complete.mp4", example_dir / name)
                    examples[category] = {"case": row["case"], "file": f"examples/{name}", "sha256": sha256(example_dir / name)}
        archive.add(analysis, arcname="analysis")
        archive.add(args.run / "source_bank.json", arcname="source_bank.json")
        for path in sorted(args.run.glob("worker-*.txt")):
            archive.add(path, arcname=f"logs/{path.name}", recursive=False)
    with tarfile.open(temp, "r:gz") as archive:
        names = archive.getnames()
        assert sum(p.endswith("/complete.mp4") for p in names) == 560
        assert sum(p.endswith("/trajectory.npz") for p in names) == 560
        chosen = records[0].parent
        in_archive = archive.extractfile(f"cases/{chosen.name}/trajectory.npz")
        assert hashlib.file_digest(in_archive, "sha256").hexdigest() == sha256(chosen / "trajectory.npz")
    temp.rename(asset)
    for file in analysis.iterdir():
        # All 56,560 response rows and the trained readers remain in the full archive.
        if file.name not in ("ridge_coefficients.npz","curves.csv"):
            shutil.copyfile(file, args.publish / file.name)
    shutil.copyfile(args.run / "source_bank.json", args.publish / "source_bank.json")
    index = {"asset": asset.name, "bytes": asset.stat().st_size, "sha256": sha256(asset),
             "cases": len(records), "steps": summary["steps"], "frames_per_video": 101,
             "examples": examples, "example_rule": "lexicographic first held-out seed/condition for each terminal outcome at unit action scale; nominal repeats excluded"}
    (args.publish / "artifact.json").write_text(json.dumps(index, indent=2)+"\n")


if __name__ == "__main__":
    main()
