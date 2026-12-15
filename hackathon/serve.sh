#!/usr/bin/env bash
# Serve the editable team checkout inside its assigned participant container.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
: "${E2_OPENWAM_URL:?Set the assigned OpenWAM URL}"
: "${E2_OPENWAM_TOKEN_FILE:?Set the path to the mounted OpenWAM token}"
python3 /opt/dexbench-e2/control.py health
export BASE_URL="$E2_OPENWAM_URL"
BASE_TOKEN=$(cat "$E2_OPENWAM_TOKEN_FILE")
export BASE_TOKEN
cd "$repo/submission"
export PYTHONPATH="$repo/submission:$repo/source/dexbench_policy_server:/opt/dexbench-e2"
exec /usr/bin/python3 -m dexbench_policy_server --policy wrapper:Wrapper \
    --host 127.0.0.1 --port 5818 --token-file "${E2_STATE:-/tmp/dexbench-e2}/api-token"
