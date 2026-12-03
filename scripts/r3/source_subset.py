"""Use authenticated gh to materialize pinned source blobs when a large upstream checkout is unavailable."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


PINNED = {
    "droid_platform":("droid-dataset/droid","33ae6a67274f36d2e29525b86f23a56616ef43a7"),
    "droid_octo":("octo-models/octo","85b83fc19657ab407a7f56558a5384ae56fe453b"),
}


def useful(name,path):
    if path.lower() in ("license","license.md","license.txt","readme.md","setup.py"):
        return True
    if name=="droid_octo":
        return path in ("octo/data/traj_transforms.py","octo/data/dataset.py","octo/data/utils/data_utils.py")
    return path.startswith("droid/") and path.endswith(".py") and ("camera" in path or "franka" in path or path in ("droid/robot_env.py","droid/misc/time.py","droid/misc/parameters.py","droid/data_collection/trajectory_collector.py","droid/data_loading/trajectory_sampler.py"))


def call(args):
    return subprocess.check_output(["gh","api",*args])


def main(dest):
    import concurrent.futures
    with tarfile.open(dest,"w:gz") as out:
        for name,(repo,commit) in PINNED.items():
            tree=json.loads(call([f"repos/{repo}/git/trees/{commit}?recursive=1"]))["tree"]
            nodes=[n for n in tree if n["type"]=="blob" and useful(name,n["path"])]
            def blob(node):
                data=call(["-H","Accept: application/vnd.github.raw+json",f"repos/{repo}/git/blobs/{node['sha']}"])
                expected=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
                if expected!=node["sha"]:
                    raise ValueError(node["path"])
                return node,data
            with concurrent.futures.ThreadPoolExecutor(5) as pool:
                for n,data in pool.map(blob,nodes):
                    info=tarfile.TarInfo(name+"-source/"+n["path"]);info.size=len(data)
                    out.addfile(info,io.BytesIO(data))
            record={"repository":repo,"commit":commit,"retrieval":"verified partial GitHub Git tree/blob objects","files":{n["path"]:n["sha"] for n in nodes}}
            b=json.dumps(record,indent=2).encode()
            meta=tarfile.TarInfo(name+"-source/source-lock.json");meta.size=len(b);out.addfile(meta,io.BytesIO(b))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("destination",type=Path);main(p.parse_args().destination)
