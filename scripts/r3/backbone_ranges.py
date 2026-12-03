"""Continue an interrupted official DistilBERT transfer from its verified-content prefix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import requests


SHA="5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063"
SIZE=267954768
REV="12040accade4e8a0f71eabdb258fecc2e7e948be"
URL=f"https://hf-mirror.com/distilbert/distilbert-base-uncased/resolve/{REV}/model.safetensors"


def tail(path, receipt):
    partial=path.with_suffix(path.suffix+".partial")
    start=partial.stat().st_size if partial.exists() else 0
    headers=requests.head(URL,timeout=(10,30),allow_redirects=False).headers
    if headers["X-Linked-Etag"].strip('"')!=SHA or int(headers["X-Linked-Size"])!=SIZE:
        raise ValueError("unexpected immutable release object")
    if not 0<=start<=SIZE: raise ValueError("oversize prefix")
    ranges=[(i,min(i+8*2**20,SIZE)-1) for i in range(start,SIZE,8*2**20)]
    def download(span):
        lo,hi=span
        p=partial.with_name(partial.name+f".{lo}-{hi}")
        if p.exists() and p.stat().st_size==hi-lo+1: return p
        for attempt in range(5):
            try:
                with requests.get(URL,headers={"Range":f"bytes={lo}-{hi}","Accept-Encoding":"identity"},stream=True,timeout=(10,90)) as response:
                    if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {lo}-{hi}/{SIZE}":
                        raise ValueError("server ignored pinned range")
                    with p.open("wb") as dst:
                        for chunk in response.iter_content(2**17): dst.write(chunk)
                if p.stat().st_size!=hi-lo+1:raise IOError("truncated range")
                print(lo,hi,flush=True);return p
            except (requests.RequestException,OSError,ValueError):
                if attempt==4:raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(4) as pool:
        parts=list(pool.map(download,ranges))
    with partial.open("ab") as dst:
        if dst.tell()!=start: raise ValueError("prefix is still active")
        for part in parts:
            with part.open("rb") as src:
                for block in iter(lambda:src.read(2**20),b""):dst.write(block)
    with partial.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=SHA: raise ValueError("whole-model content hash mismatch")
    partial.replace(path)
    for part in parts: part.unlink()
    receipt.write_text(json.dumps({"revision":REV,"sha256":digest,"bytes":SIZE,"resumed_prefix_bytes":start,"completed_disjoint_ranges":ranges},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("asset",type=Path);p.add_argument("receipt",type=Path)
    a=p.parse_args();tail(a.asset,a.receipt)
