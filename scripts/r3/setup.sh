#!/usr/bin/env bash
set -euo pipefail
base=${PIPER_RESEARCH_ROOT:-/root/autodl-tmp/piper-round01}
mkdir -p "$base"/{upstream,envs,data/r3,runs/r3}
case "$1" in
  env)
    /root/miniconda3/bin/python -m venv --system-site-packages "$base/envs/r3"
    "$base/envs/r3/bin/pip" --disable-pip-version-check install h5py==3.12.1 google-crc32c==1.7.1 scikit-learn==1.6.1 matplotlib==3.10.1
    "$base/envs/r3/bin/python" -m pip freeze > "$base/runs/r3/pip-freeze.txt"
    ;;
  sources)
    source /etc/network_turbo >/dev/null
    while read -r name repo version; do
      path="$base/upstream/$name"
      if [[ ! -d "$path/.git" ]]; then git init -q "$path"; git -C "$path" remote add origin "https://github.com/$repo.git"; fi
      if ! git -C "$path" cat-file -e "$version^{commit}" 2>/dev/null; then git -C "$path" fetch -q --depth=1 origin "$version"; fi
      git -C "$path" checkout -q --detach "$version"
      git -C "$path" rev-parse HEAD
    done <<'SOURCES'
droid_policy droid-dataset/droid_policy_learning 9a29c832b4c81bf38401111f5e4cdddaca217581
droid_platform droid-dataset/droid 33ae6a67274f36d2e29525b86f23a56616ef43a7
droid_octo octo-models/octo 85b83fc19657ab407a7f56558a5384ae56fe453b
SOURCES
    ;;
  *) exit 2 ;;
esac
