#!/bin/bash
set -euo pipefail

if [[ "${1:-}" != gs://* ]]; then
    echo "usage: $(basename "$0") gs://<bucket>/<path>" >&2
    exit 1
fi

SRC="${1%/}"
DEST="./profile/${SRC#gs://*/}"

mkdir -p "$DEST"
gcloud storage cp -r "$SRC/*" "$DEST"
uvx --from tensorboard --with tensorboard-plugin-profile tensorboard --logdir "$DEST"
