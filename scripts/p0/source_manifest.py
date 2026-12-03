"""Check locally used source bytes against the pinned upstream Git trees."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SAMPLES = {
    "neuralactuator": ["NeuralActuator/configs/pick_place.yaml",
                       "NeuralActuator/train_actuator_diffsim.py"],
    "maniskill": ["examples/baselines/diffusion_policy/train_rgbd.py", "mani_skill/envs/tasks/tabletop/push_cube.py"],
    "droid_platform": ["README.md", "droid/robot_env.py", "droid/franka/robot.py"],
    "droid_policy": ["examples/droid_dataloader.py", "robomimic/utils/rlds_utils.py"],
    "octo_dependency": ["octo/data/traj_transforms.py"],
    "diffusion_policy_reference": ["README.md"],
    "dino_wm": ["README.md"],
}


def git(folder, *args):
    return subprocess.run(["git", "-C", str(folder), *args], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads((REPO / "configs/upstream_lock.json").read_text())
    tree_receipts = json.loads((REPO / "data_manifests/p0/remote_source_trees.json").read_text())
    entries = []
    for spec in lock["repositories"]:
        key = spec["id"]
        directory = args.upstream / key
        if key == "octo_dependency" and not directory.exists():
            directory = args.upstream / "droid_octo"
        from_blobs = key in tree_receipts and directory.with_name(directory.name+"-source").exists()
        if from_blobs:
            directory = directory.with_name(directory.name+"-source")
        entry = {"id": key, "repository": spec["repository"], "requested_commit": spec["commit"],
                 "role": spec["role"], "directory": str(directory)}
        entry["source_format"] = "verified source selection" if from_blobs else "git checkout"
        if from_blobs:
            receipt = tree_receipts[key]
            assert receipt["commit"] == spec["commit"]
            entry["checked_out_commit"] = None
            entry["upstream_tree_sha"] = receipt["tree_sha"]
        else:
            rev = git(directory, "rev-parse", "--verify", "HEAD")
            entry["checked_out_commit"] = rev.stdout.strip() if rev.returncode == 0 else None
        license_roots = [directory]
        if spec.get("subdirectory"):
            license_roots.append(directory / spec["subdirectory"])
        licenses = sorted(p for root in license_roots for p in root.glob("*") if p.is_file() and
                          p.name.lower().startswith(("license", "licence", "copying")))
        entry["licenses_present"] = [{"path": str(p.relative_to(directory)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                                      for p in licenses]
        files = []
        for filename in SAMPLES[key]:
            path = directory / filename
            record = {"path": filename, "exists": path.is_file(), "matches_pinned_blob": None}
            if path.is_file():
                body = path.read_bytes()
                actual = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
                record.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), git_blob=actual)
                if from_blobs:
                    record["matches_pinned_blob"] = actual == tree_receipts[key]["files"][filename]
                else:
                    expected = git(directory, "rev-parse", "--verify", f"{spec['commit']}:{filename}")
                    if expected.returncode == 0:
                        record["matches_pinned_blob"] = (actual == expected.stdout.strip())
            files.append(record)
        entry["sampled_files"] = files
        entries.append(entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
