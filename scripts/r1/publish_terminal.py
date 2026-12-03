"""Publish the natural R1 endpoint from the host that already owns GitHub access."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = "kaiwen123-yang/piper-arm-test"
TAG = "round-01-20261203"
BASE = "/root/autodl-tmp/piper-round01/runs/r1/terminal_archive"
INDEX = "r1-omx-scratch-archive-index.json"
NAMES = {"r1-omx-scratch-checkpoints.tar.gz", "r1-omx-scratch-execution.tar.gz"}
GIT = ["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential"]


def call(argv, cwd=None):
    return subprocess.check_output(argv, cwd=cwd, text=True, encoding="utf8", errors="replace").strip()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def remote_state():
    command = (f"if test -s {BASE}/{INDEX}; then echo ready; "
               "elif tmux has-session -t piper-r1-official 2>/dev/null || "
               "tmux has-session -t piper-r1-archive 2>/dev/null; then echo running; else echo stopped; fi")
    return call(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "d54", command])


def download(directory, name, expected=None):
    path = directory / name
    if expected and path.exists() and file_digest(path) == expected:
        return path
    partial = directory / (name + ".partial")
    call(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", f"d54:{BASE}/{name}", str(partial)])
    if expected and file_digest(partial) != expected:
        raise ValueError(f"bad downloaded SHA-256: {name}")
    partial.replace(path)
    return path


def release_upload(path):
    def assets():
        return json.loads(call(["gh", "release", "view", TAG, "-R", REPO, "--json", "assets"]))["assets"]
    digest = "sha256:" + file_digest(path)
    matches = [a for a in assets() if a["name"] == path.name]
    if not matches:
        call(["gh", "release", "upload", TAG, str(path), "-R", REPO])
        matches = [a for a in assets() if a["name"] == path.name]
    if len(matches) != 1 or matches[0]["digest"] != digest:
        raise ValueError(f"server digest mismatch: {path.name}")


def publish(directory):
    index = download(directory, INDEX)
    packages = json.loads(index.read_text())["archives"]
    if {p["file"] for p in packages} != NAMES:
        raise ValueError("unexpected R1 endpoint package list")
    for p in packages:
        release_upload(download(directory, p["file"], p["sha256"]))
    release_upload(index)
    repo = directory / "r1-terminal-publication"
    if not (repo / ".git").is_dir():
        call(GIT + ["clone", "--depth=1", "https://github.com/"+REPO+".git", str(repo)])
    if call(GIT + ["remote","get-url","origin"], repo) != "https://github.com/"+REPO+".git":
        raise ValueError("unexpected publication repository")
    target = repo / "reports/r1/terminal"
    target.mkdir(exist_ok=True, parents=True)
    evidence_path = directory / "r1-omx-scratch-execution.tar.gz"
    wanted = {"training/scalars/training_evidence.json": "training_evidence.json",
              "training/scalars/training_curve.csv.gz": "training_curve.csv.gz"}
    wanted.update({f"{stage}/outputs/pick_place_eval.json": stage+".json"
                   for stage in ["best_test","best_val","final"]})
    with tarfile.open(evidence_path) as archive:
        for member, filename in wanted.items():
            (target/filename).write_bytes(archive.extractfile(member).read())
    (target/INDEX).write_bytes(index.read_bytes())
    info = json.loads((target/"training_evidence.json").read_text())
    if info["exit_code"] != 0:
        raise ValueError("official training did not exit cleanly")
    when = datetime.now().astimezone().isoformat(timespec="seconds")
    curve = repo / "scripts/r1/figure_official.py"
    call([sys.executable, str(curve),"--curve",str(target/"training_curve.csv.gz"),
          "--released",str(repo/"reports/r1/official_release/pick_place_eval.json"),
          "--out",str(target/"terminal_curve.png")], repo)
    stop = "官方早停触发" if info["official_early_stop"] else "官方训练正常结束"
    body = ["## R1 官方从零训练终点", "", f"{stop}。最后一个已记录的零基迭代编号为 {info['last_epoch']}，原始事件包含 {info['raw_scalar_count']} 个标量。权重选择、验证初始化、测试参与早停和未来遥测的口径见 R1 专项报告。", "",
            "| 检查点 | J1 / J2 / J3 / J4 MAE（°） | 单指 MAE（mm） |", "|---|---:|---:|"]
    for stage in ["best_test","best_val","final"]:
        values = json.loads((target/(stage+".json")).read_text())["AVERAGE"]
        joints = " / ".join(f"{values['J'+str(i)]:.3f}" for i in range(1,5))
        body.append(f"| {stage} | {joints} | {values['J5']:.3f} |")
    body += ["", "[终点指标与训练曲线](r1/terminal/) · [训练日志、全部权重和逐轨迹结果](https://github.com/"+REPO+"/releases/tag/"+TAG+")"]
    report = repo/"reports/ROUND_01_REPORT.md"
    content = report.read_text(encoding="utf8")
    if body[0] not in content:
        content = re.sub(r"(?m)^\| R1-O[^\n]*", "| R1-O　NeuralActuator 官方复现 | 从零训练自然结束，best_test、best_val、最终模型均已逐轨迹重评。 | completed |", content)
        report.write_text(content.rstrip()+"\n\n"+"\n".join(body)+"\n", encoding="utf8")
        status = repo/"reports/STATUS.md"
        content = re.sub(r"(?m)^\| R1 \|[^\n]*", "| R1 | completed | 发布权重、从零训练终点及三种选择权重已分别完成官方评估 |", status.read_text(encoding="utf8"))
        status.write_text(content.rstrip()+"\n\n"+f"{when}　官方执行器终点已发布，见[终点回执](r1/terminal/training_evidence.json)。\n",encoding="utf8")
        reg = repo/"reports/run_registry.jsonl"
        with reg.open("a",encoding="utf8") as f:
            for ident in ("R1-O-scratch","R1-O"):
                f.write(json.dumps(dict(event_at=when,experiment_id=ident,stage="R1",protocol_kind="official_reproduction",status="completed",metrics="reports/r1/terminal/final.json",evidence="reports/r1/terminal/training_evidence.json"))+"\n")
        dayname=when[:10]
        day=repo/f"reports/{dayname}_WORKLOG.md"
        with day.open("a",encoding="utf8") as f:
            if day.stat().st_size==0: f.write(f"# {dayname} 工作记录\n")
            f.write(f"\n{when}　{stop}。完成三次 GPU 终点评估、两份归档的服务器 SHA-256 对照，并发布[终点指标](r1/terminal/training_evidence.json)。\n")
    if call(GIT + ["status","--porcelain"],repo):
        call(GIT+["add","--","reports"],repo)
        call(GIT+["diff","--cached","--check"],repo)
        call(GIT+["commit","-m","Publish the completed official OMX training and all endpoint evaluations"],repo)
    call(GIT+["pull","--rebase","origin","main"],repo)
    call(GIT+["push","origin","HEAD:main"],repo)
    sha=call(GIT+["rev-parse","HEAD"],repo)
    published=call(["gh","api",f"repos/{REPO}/commits/main","-q",".sha"])
    if published!=sha:
        raise ValueError("published revision changed; inspect before claiming delivery")
    (directory/"r1-terminal-commit.txt").write_text(sha+"\n")
    subprocess.run(["ssh","-o","BatchMode=yes","d54","touch /root/autodl-tmp/piper-round01/runs/p0/resources-v2.stop"],check=False)
    print("Published",sha,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--probe",action="store_true")
    args=ap.parse_args()
    if args.probe:
        print(remote_state(),call(["gh","api",f"repos/{REPO}","-q",".full_name"]),flush=True)
        return
    args.archive.mkdir(exist_ok=True,parents=True)
    print("Monitoring D54 R1 endpoint",flush=True)
    while True:
        try:
            state=remote_state()
            if state=="ready":
                publish(args.archive)
                return
            if state=="stopped":
                raise SystemExit("Training and archive sessions ended without a verified terminal receipt")
        except (subprocess.CalledProcessError,OSError) as exc:
            print(datetime.now().isoformat(timespec="seconds"),str(exc),flush=True)
        time.sleep(120)


if __name__ == "__main__":
    main()
