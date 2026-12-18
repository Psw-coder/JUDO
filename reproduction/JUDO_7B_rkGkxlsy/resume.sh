#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if screen -ls | grep -q '[.]judo7b_reproduction[[:space:]]'; then
    printf 'The replication screen is already active.\n'
    exit 1
fi
if [[ "$(cat progress 2>/dev/null)" == complete ]]; then
    printf 'The replication is already complete.\n'
    exit 0
fi
screen -dmS judo7b_reproduction bash -c 'cd "$1"; exec bash pipeline.sh' _ "$PWD"
