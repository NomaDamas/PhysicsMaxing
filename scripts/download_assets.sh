#!/usr/bin/env bash
# Download the assets into assets/: the snapshot of the RLWRLD/DexBench-assets Hugging Face dataset that
# reproducibility/assets.lock.json pins.
#
#   ./scripts/download_assets.sh                                  # every asset
#   ./scripts/download_assets.sh --include "env/e4_hotel_fb/**"  # part of them; paths are relative to assets/
#   ./scripts/download_assets.sh --prune                         # every asset, and delete files the snapshot does not have
#
# Requires the hf CLI (pip install -U huggingface_hub) and python3. The download fetches only the files that are
# missing or changed. With --include it also fetches every file that the receipt lists as stored in Git, not LFS
# (indexes, reference views, sidecars and documents; about 7 MB): the code reads some of them for every asset.
# Then the script checks what it downloaded: the snapshot's receipt
# (assets/asset-upload-manifest.json) must name the assets tree the lock pins, and every file must have the size
# and SHA-256 that the receipt records. Without --include it also refuses files that the snapshot does not have
# (an earlier snapshot can leave some after a git pull); --prune deletes them.
# Run it on the host as your own user, not from a container: files that a container writes are root-owned.
# Git ignores assets/.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)
export PYTHONPATH="${REPO_ROOT}/source/dexbench_arena${PYTHONPATH:+:${PYTHONPATH}}"

INCLUDES=()
PRUNE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --include) INCLUDES+=("${2:?--include takes a path pattern}"); shift 2 ;;
    --prune) PRUNE=1; shift ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "download_assets.sh: unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done
if [ "${PRUNE}" = 1 ] && [ "${#INCLUDES[@]}" -gt 0 ]; then
  echo "download_assets.sh: --prune needs the whole snapshot; it takes no --include" >&2
  exit 2
fi
if ! command -v hf >/dev/null 2>&1; then
  echo "hf CLI not found: pip install -U huggingface_hub" >&2
  exit 1
fi

python3 - "${REPO_ROOT}" "${PRUNE}" "${INCLUDES[@]}" <<'PY'
import subprocess
import sys
from pathlib import Path
from dexbench_arena.assets.snapshot import (
    RECEIPT, ReceiptDownloadRequired, changed_files, extra_files, read_lock, read_receipt, receipt_identity_problems,
    selected_files, shared_files, snapshot_problems, validate_download_directory,
)

root, prune, include = Path(sys.argv[1]), sys.argv[2] == "1", sys.argv[3:]
assets = root / "assets"
lock = read_lock(root)
if lock is None:
    sys.exit("download_assets.sh: this checkout has no reproducibility/assets.lock.json")


def download(*args):
    # hf 0.x requires positional filenames immediately after the repository ID.
    command = ["hf", "download", "--repo-type", "dataset", "--revision", lock["revision"],
               "--local-dir", str(assets), lock["repo_id"], *args]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


print(f"Downloading {lock['repo_id']}@{lock['revision']} into assets/", flush=True)
try:
    validate_download_directory(assets)
    assets.mkdir(exist_ok=True)
    try:
        receipt = read_receipt(assets, lock)
    except ReceiptDownloadRequired:
        download(RECEIPT, "--force-download")
        receipt = read_receipt(assets, lock)
    identity_problems = receipt_identity_problems(receipt, lock)
    if identity_problems:
        sys.exit("\n".join(identity_problems))

    changed = changed_files(assets, receipt, include)
    if changed:
        print(f"Downloading {len(changed)} changed file{'s' if len(changed) > 1 else ''} again", flush=True)
    # Request fresh bytes even when hf considers the cached timestamp current.
    for start in range(0, len(changed), 128):
        download(*changed[start:start + 128], "--force-download")
    if include:
        shared = shared_files(receipt)
        if shared:
            download(*shared)
        # Each hf CLI version accepts a single pattern per call.
        for pattern in include:
            download("--include", pattern)
    else:
        download()
except ValueError as error:
    sys.exit(str(error))
except subprocess.CalledProcessError as error:
    sys.exit(error.returncode)

if prune:
    for relative in extra_files(assets, receipt):
        (assets / relative).unlink()
        print(f"pruned assets/{relative}")
problems = snapshot_problems(assets, lock, include)
if problems:
    shown = "\n  ".join(problems[:20])
    more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
    sys.exit(f"assets/ is not {lock['repo_id']}@{lock['revision']}:\n  {shown}{more}\n"
             "Run ./scripts/download_assets.sh again; --prune deletes the files that the snapshot does not have.")
checked = len(selected_files(receipt, include))
print(f"assets/: {checked} files match {lock['repo_id']}@{lock['revision'][:12]} "
      f"(assets tree {lock['source_assets_tree'][:12]})")
PY
