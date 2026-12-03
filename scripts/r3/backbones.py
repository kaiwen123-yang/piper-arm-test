"""Pin the two released visual/language backbones required by the native DROID policy."""
from pathlib import Path
import hashlib
import json
import sys
import time

import requests


def get(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(5):
        try:
            if not path.exists():
                with requests.get(url, stream=True, timeout=(10, 120)) as response:
                    response.raise_for_status()
                    with partial.open("wb") as sink:
                        for block in response.iter_content(2**20):
                            sink.write(block)
                partial.replace(path)
            with path.open("rb") as source:
                sha = hashlib.file_digest(source, "sha256").hexdigest()
            print(path.name, path.stat().st_size, sha, flush=True)
            return {"url":url, "name":path.name, "size":path.stat().st_size,"sha256":sha}
        except (OSError, requests.RequestException):
            if attempt==4:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    base=Path(sys.argv[1])
    sha="12040accade4e8a0f71eabdb258fecc2e7e948be"
    model=base/"hub/models--distilbert-base-uncased"
    from concurrent.futures import ThreadPoolExecutor
    files=[("https://hf-mirror.com/distilbert/distilbert-base-uncased/resolve/"+sha+"/"+name,model/"snapshots"/sha/name) for name in ("config.json","vocab.txt","tokenizer.json","tokenizer_config.json","model.safetensors")]
    files.append(("https://download.pytorch.org/models/resnet50-0676ba61.pth",base/"torch/hub/checkpoints/resnet50-0676ba61.pth"))
    with ThreadPoolExecutor(4) as pool:
        result=list(pool.map(lambda pair:get(*pair),files))
    if not result[-1]["sha256"].startswith("0676ba61"):
        raise ValueError("unexpected torchvision checkpoint")
    (model/"refs").mkdir(exist_ok=True)
    (model/"refs/main").write_text(sha)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n")
