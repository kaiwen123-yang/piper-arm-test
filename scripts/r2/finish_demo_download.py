"""Resume the verified official HDF5 object using independent HTTP byte ranges."""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import time

import requests

REVISION = "d674485bbffdd533914e52d272fdda34c0515608"
SHA256 = "d74a4c0efdbf68cb5512dabfc9dfa2759fb53c7f221b15ded92b0d03533f3f2b"
SIZE = 26480047
BLOCK_SIZE = 1024 * 1024


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--origin", default="https://huggingface.co")
    args = parser.parse_args()
    path = args.path
    if path.exists():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256
        return
    partial = path.with_suffix(".h5.partial")
    start = partial.stat().st_size if partial.exists() else 0
    url = (f"{args.origin}/datasets/haosulab/ManiSkill_Demonstrations/resolve/"
           f"{REVISION}/demos/PushCube-v1/motionplanning/trajectory.h5")
    if not 0 <= start <= SIZE:
        raise ValueError(f"invalid partial length {start}")
    def fetch(offset):
        last = min(offset + BLOCK_SIZE, SIZE) - 1
        head = {"Range": f"bytes={offset}-{last}"}
        for attempt in range(5):
            try:
                response = requests.get(url, params={"range_start": offset}, headers=head,
                                        timeout=(15, 40))
                response.raise_for_status()
                expected = f"bytes {offset}-{last}/{SIZE}"
                if response.headers.get("Content-Range") != expected:
                    raise ValueError(f"range response mismatch for {offset}")
                if len(response.content) != last - offset + 1:
                    raise ValueError("truncated range response")
                return response.content
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(1 + attempt)
    print(f"resume at {start} of {SIZE}", flush=True)
    with partial.open("ab") as out, concurrent.futures.ThreadPoolExecutor(6) as pool:
        for chunk in pool.map(fetch, range(start, SIZE, BLOCK_SIZE)):
            out.write(chunk)
            out.flush()
            print(out.tell(), flush=True)
    if hashlib.sha256(partial.read_bytes()).hexdigest() != SHA256:
        raise ValueError("SHA-256 mismatch for official Hugging Face object")
    os.replace(partial, path)
    print(SHA256, path.name, flush=True)


if __name__ == "__main__":
    main()
