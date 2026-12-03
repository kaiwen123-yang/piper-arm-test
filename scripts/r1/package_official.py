"""Archive verified terminal R1 checkpoints, event streams, logs and all selected predictions."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def add_package(out, name, members):
    name = "r1-"+name+".tar.gz"
    path = out/name
    if path.exists():
        raise FileExistsError(path)
    entries = [{"path":alias,"bytes":file.stat().st_size,"sha256":file_hash(file)} for alias,file in members]
    partial = path.with_suffix(".partial")
    with tarfile.open(partial,mode="w:gz",compresslevel=5) as archive:
        for alias,file in members:
            archive.add(file,arcname=alias,recursive=False)
    with tarfile.open(partial) as archive:
        if [x.name for x in archive.getmembers()] != [r["path"] for r in entries]:
            raise RuntimeError("Archive entry mismatch")
        for row in entries:
            with archive.extractfile(row["path"]) as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=row["sha256"]:
                    raise RuntimeError("Readback mismatch: "+row["path"])
    partial.replace(path)
    return dict(file=name,bytes=path.stat().st_size,sha256=file_hash(path),members=entries)


def main(runs, tag, scalar_dir, out):
    out.mkdir(parents=True,exist_ok=True)
    training=runs/("official_train_"+tag)
    stages={"training":training,**{s:runs/(s+"_"+tag) for s in ["best_test","best_val","final"]}}
    for directory in stages.values():
        if (directory/"exit_code").read_text().strip()!="0":
            raise RuntimeError(f"Run has no successful terminal exit: {directory}")
    outputs=training/"outputs"
    weights=sorted(outputs.glob("pick_place_params*.pkl"))
    expected={"pick_place_params"+suffix+".pkl" for suffix in ("","_best_train","_best_val","_best_test","_last")}
    if not expected.issubset({p.name for p in weights}):
        raise RuntimeError("Missing official checkpoint")
    checkpoint_files=[("weights/"+f.name,f) for f in weights]
    checkpoint_files.append(("config/pick_place.yaml",training/"configs/pick_place.yaml"))
    checkpoint_files.append(("upstream/LICENSE",training/"configs/../LICENSE"))
    packages=[add_package(out,"omx-scratch-checkpoints",checkpoint_files)]
    evidence=[]
    for k, directory in stages.items():
        for f in sorted(directory.iterdir()):
            if f.is_file() and not f.is_symlink():
                evidence.append((f"{k}/{f.name}",f))
        if k!="training":
            for f in sorted((directory/"outputs").rglob("*")):
                if f.is_file():
                    evidence.append((f"{k}/outputs/{f.relative_to(directory/'outputs').as_posix()}",f))
    tb_dir=next((outputs/"logs_pick_place").glob("run_*"))
    for f in sorted(tb_dir.iterdir()):
        if f.is_file() and f.suffix!=".pkl":
            evidence.append(("training/upstream_log/"+f.name,f))
    if not (scalar_dir/"all_scalars.csv.gz").exists():
        raise ValueError("Missing complete scalar export")
    for f in sorted(scalar_dir.iterdir()):
        if f.is_file():
            evidence.append(("training/scalars/"+f.name,f))
    packages.append(add_package(out,"omx-scratch-execution",evidence))
    (out/"r1-omx-scratch-archive-index.json").write_text(json.dumps(dict(stages={k:v.name for k,v in stages.items()},archives=packages),indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",type=Path,required=True)
    ap.add_argument("--tag",required=True)
    ap.add_argument("--scalar-dir",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    main(**vars(ap.parse_args()))
