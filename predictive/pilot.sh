#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
prefix=${1:-pilot}
[[ $prefix =~ ^[a-zA-Z0-9_-]+$ ]]
variants=(C D E F)
for gpu in 0 1 2 3; do
    variant=${variants[gpu]}
    name=${prefix}_${variant}
    tmux new-session -d -s "judo_$name" bash predictive/launch.sh "$gpu" "$variant" "$name"
done
