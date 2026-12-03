"""Write numeric delivery artifacts and a manifest without copying raw recordings into Git."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def collect(base,repo):
    root=base/"runs/r3"
    report=repo/"reports/r3"
    manifest=repo/"data_manifests/r3"
    model_files=[]
    for name in ("wrist-policy","state-response","wrist-response","state-command1","wrist-command1","native-exterior"):
        d=root/name
        if not (d/"test.json").exists():
            continue
        for p in d.glob("*.json"):
            copy(p,report/name/p.name)
        log=root/(name+".log")
        if log.exists():
            copy(log,report/name/"training.txt")
        for file in sorted(d.glob("*.pt")):
            artifact={"run":name,"file":file.name,"bytes":file.stat().st_size,"sha256":digest(file),"d54_path":str(file),"role":"weights_only" if file.name.startswith("best") else "optimizer_sampler_and_rng_snapshot_no_verified_exact_resume"}
            release_name="r3-native-exterior.tar.zst" if name=="native-exterior" else "r3-research-models.tar.gz"
            artifact["release_url"]="https://github.com/kaiwen123-yang/piper-arm-test/releases/download/round-01-20261203/"+release_name
            artifact["release_representation"]="lossless_delta_against_pinned_ResNet50" if name=="native-exterior" else name+"/"+file.name
            if file.name.startswith("best") and name!="native-exterior":
                # All three small, first-party research weights together use under 800 KiB.
                dest=report/name/"selected-weights.pt.gz"
                import gzip
                with file.open("rb") as src, dest.open("wb") as raw:
                    with gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as z:
                        shutil.copyfileobj(src,z)
                artifact.update(git_file=str(dest.relative_to(repo)),compressed_sha256=digest(dest))
            model_files.append(artifact)
    (report/"artifacts.json").write_text(json.dumps(model_files,indent=2)+"\n")
    for name in ("droid_octo","droid_platform"):
        copy(base/"upstream"/(name+"-source")/"source-lock.json",manifest/(name+"_source.json"))
    for name in ("pip-freeze-research","pip-freeze-native"):
        if (root/(name+".txt")).is_file():
            # Enumerate de-identified installed distributions; avoid unrelated host editable paths.
            names=sorted(line for line in (root/(name+".txt")).read_text().splitlines() if "==" in line and "@" not in line and "://" not in line and not line.startswith("-e"))
            (report/(name+".txt")).write_text("\n".join(names)+"\n")
    copy(next((root/"native-config/json").glob("*.json")),report/"native-generated.json")
    for src,dest in (("download.log","download.txt"),("prepare.log","decode.txt"),("sources.log","source-first-attempt.txt"),("sources-retry.log","source-second-attempt.txt")):
        if (root/src).is_file():
            copy(root/src,report/"logs"/dest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path);p.add_argument("repo",type=Path)
    a=p.parse_args();collect(a.base,a.repo)
