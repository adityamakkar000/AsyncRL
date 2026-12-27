#!/bin/bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "usage: $(basename "$0") gs://<bucket>/<path> [gs://<bucket>/<path> ...]" >&2
    exit 1
fi

DESTS=()
for arg in "$@"; do
    if [[ "$arg" != gs://* ]]; then
        echo "not a gs:// path: $arg" >&2
        exit 1
    fi
    SRC="${arg%/}"
    DEST="./profile/${SRC#gs://*/}"
    mkdir -p "$DEST"
    gcloud storage cp -r "$SRC/*" "$DEST"
    DESTS+=("$DEST")
done

LOGDIR="${DESTS[0]}"
for DEST in "${DESTS[@]:1}"; do
    while [[ "$DEST/" != "$LOGDIR/"* ]]; do
        LOGDIR="$(dirname "$LOGDIR")"
    done
done

uvx --from tensorboard --with tensorboard-plugin-profile tensorboard --logdir "$LOGDIR"
