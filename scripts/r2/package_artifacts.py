"""Build the public R2 evidence and checkpoint archives after formal evaluation."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def add_dir(archive, root, prefix):
    for file in sorted(root.rglob("*")):
        if file.is_file():
            archive.add(file, arcname=str(Path(prefix) / file.relative_to(root)), recursive=False)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    r2 = args.root / "runs" / "r2"
    formal = r2 / "formal"
    assert json.loads((formal / "summary.json").read_text())["n"] == 100
    report = args.repo / "reports/r2"
    scripts = args.repo / "scripts/r2"
    subprocess.run([sys.executable, str(scripts / "check_initials.py"),
                    "--official", str(args.official), "--formal", str(formal),
                    "--output", str(report / "formal/initial_state_audit.csv")], check=True)
    published_scripts = sorted(scripts.glob("*.py")) + sorted(scripts.glob("*.sh"))
    post_lock = {"captured": dt.datetime.now().astimezone().isoformat(),
                 "prior_lock_sha256": digest(report / "run_lock.json"),
                 "script_sha256": {p.name: digest(p) for p in published_scripts}}
    (report / "postprocess_lock.json").write_text(json.dumps(post_lock, indent=2) + "\n")
    nominal = args.official / "runs" / "dp_pushcube_nominal_rgb_s1"
    checkpoints = args.output / "r2-pushcube-checkpoints.tar"
    with tarfile.open(checkpoints, "w") as arc:
        add_dir(arc, nominal / "checkpoints", "checkpoints")
        arc.add(args.official / "selected_checkpoint.sha256", arcname="selected_checkpoint.sha256")
        arc.add(args.repo / "configs/r2/nominal.json", arcname="nominal.json")
    evidence = args.output / "r2-pushcube-evidence.tar.gz"
    with tarfile.open(evidence, "w:gz", compresslevel=2) as arc:
        for script in published_scripts:
            arc.add(script, arcname=f"implementation/{script.name}", recursive=False)
        arc.add(report / "run_lock.json", arcname="provenance/run_lock.json")
        arc.add(report / "postprocess_lock.json", arcname="provenance/postprocess_lock.json")
        arc.add(report / "official_reset_probe.json", arcname="provenance/official_reset_probe.json")
        arc.add(report / "formal/initial_state_audit.csv", arcname="formal/initial_state_audit.csv")
        arc.add(report / "formal/initial_state_audit.json", arcname="formal/initial_state_audit.json")
        add_dir(arc, formal, "formal")
        add_dir(arc, r2 / "recorder-dev", "dev")
        add_dir(arc, args.official / "train-workload", "training")
        add_dir(arc, args.official / "formal-workload", "formal-workload")
        add_dir(arc, r2 / (args.replay.name+"-workload"), "replay-workload")
        add_dir(arc, nominal / "videos", "training-eval-videos")
        add_dir(arc, r2 / "renderer-pairs", "renderer-pairs")
        # The official success filter discards the failed training conversion.
        # Keep the independent replays while excluding the original-data symlink.
        for folder in ("conversion-failure", "unfiltered-prefix"):
            for file in sorted((r2 / folder).rglob("*")):
                if file.is_file() and not file.is_symlink():
                    arc.add(file, arcname=str(Path(folder) / file.relative_to(r2 / folder)), recursive=False)
        add_dir(arc, args.repo / "data_manifests/r2", "data-manifests")
        arc.add(args.official / "train_rgbd_record.py", arcname="train_rgbd_record.py")
        arc.add(args.repo / "configs/r2/nominal.json", arcname="nominal.json")
        arc.add(r2 / "recorder-dev.json", arcname="dev-config.json")
        for i, ev in enumerate(sorted(nominal.glob("events.out.tfevents.*"))):
            arc.add(ev, arcname=f"tensorboard/events.out.tfevents.official.{i}")
        for folder in sorted(args.replay.glob("source-*")):
            for fn in ("replay.log", "command.json", "complete.json"):
                arc.add(folder/fn, arcname=f"conversion/{folder.name}/{fn}")
        arc.add(args.root / "upstream/maniskill/LICENSE", arcname="licenses/ManiSkill-LICENSE")
        arc.add(r2 / "LICENSE-3RD-PARTY", arcname="licenses/ManiSkill-LICENSE-3RD-PARTY")
    records = [{"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}
               for path in (checkpoints, evidence)]
    # Read both compressed and uncompressed payloads back and verify selected scientific files.
    selected_hash = json.loads((formal/"identity.json").read_text())["model_sha256"]
    with tarfile.open(checkpoints) as arc:
        best = "checkpoints/best_eval_success_at_end.pt"
        if best not in arc.getnames():
            best = "checkpoints/final_after_budget.pt"
        assert hashlib.file_digest(arc.extractfile(best), "sha256").hexdigest() == selected_hash
    with tarfile.open(evidence) as arc:
        code = arc.extractfile("implementation/package_artifacts.py")
        assert hashlib.file_digest(code, "sha256").hexdigest() == post_lock["script_sha256"]["package_artifacts.py"]
        assert len([m for m in arc if m.name.startswith("formal/videos/") and m.isfile()]) == 100
        first = "formal/episodes/seed-57000.npz"
        assert hashlib.file_digest(arc.extractfile(first), "sha256").hexdigest() == digest(r2/first)
    (args.output/"r2-assets.json").write_text(json.dumps(records, indent=2)+"\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
