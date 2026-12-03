"""Download only the published DROID debug release or explicitly selected raw objects."""
import argparse
import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote

import requests


URL = "https://storage.googleapis.com/storage/v1/b/gresearch/o"


def list_objects(prefix, limit=1000, delimiter=None):
    params = {"prefix": prefix, "maxResults": limit, "fields": "items(name,size,generation,md5Hash,crc32c),nextPageToken,prefixes"}
    if delimiter:
        params["delimiter"] = delimiter
    out = []
    while True:
        response = requests.get(URL, params=params, timeout=(10, 60))
        response.raise_for_status()
        payload = response.json()
        out.extend(payload.get("items", []))
        if "nextPageToken" not in payload:
            return out
        params["pageToken"] = payload["nextPageToken"]


def digests(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            sha.update(block)
            md5.update(block)
    return sha.hexdigest(), base64.b64encode(md5.digest()).decode()


def public_raw_record(obj):
    if "/metadata_" not in obj["name"]:
        return obj
    prefix=obj["name"].rsplit("/",1)[0]+"/metadata_"
    # The publisher includes a collector code in each metadata filename.
    # A public directory query plus the immutable generation identifies the same object.
    return {k:v for k,v in obj.items() if k not in ("name","url")} | {
        "name_pattern":prefix+"*.json","source_listing":URL+"?prefix="+quote(prefix,safe="")}


def fetch(obj, root):
    path = root / obj["name"].removeprefix("robotics/")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://storage.googleapis.com/download/storage/v1/b/gresearch/o/" + quote(obj["name"], safe="") + "?generation=" + obj["generation"] + "&alt=media"
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, 7):
        try:
            if not path.exists():
                with requests.get(url, timeout=(15, 90), stream=True) as result:
                    result.raise_for_status()
                    with temp.open("wb") as sink:
                        for chunk in result.iter_content(2**18):
                            sink.write(chunk)
                if temp.stat().st_size != int(obj["size"]) or digests(temp)[1] != obj["md5Hash"]:
                    raise ValueError(f"size/digest failed for {path.name}")
                temp.replace(path)
            sha, md5 = digests(path)
            if md5 != obj["md5Hash"] or path.stat().st_size != int(obj["size"]):
                raise ValueError(f"invalid existing object {path.name}")
            print(f"{path.name} {path.stat().st_size} {sha}", flush=True)
            return {**obj, "sha256": sha, "url": url}
        except (OSError, requests.RequestException, ValueError) as exc:
            print(f"attempt {attempt} {obj['name']}: {exc}", flush=True)
            if attempt == 6:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--raw-prefix", action="append")
    args = parser.parse_args()
    if args.raw_prefix:
        objects = []
        for prefix in args.raw_prefix:
            selected = [x for x in list_objects(prefix) if x["name"].endswith(("trajectory.h5", ".json")) and "/recordings/" not in x["name"]]
            if not any(x["name"].endswith("trajectory.h5") for x in selected):
                raise ValueError("no raw trajectory under " + prefix)
            objects.extend(selected)
    else:
        objects = list_objects("robotics/droid_100/1.0.0/")
        if len(objects) != 33:
            raise ValueError(f"unexpected debug release objects: {len(objects)}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda obj: fetch(obj, args.root), objects))
    if args.raw_prefix:
        results=[public_raw_record(obj) for obj in results]
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(results, indent=2) + "\n")
