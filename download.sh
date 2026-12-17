#!/usr/bin/env bash
# Download the NVFP4 W4A16 checkpoint (~26 GB, resumable) with the Hugging Face CLI.
set -euo pipefail
REPO=${REPO:-JDlondon/Realtime1-mini-Thinker-NVFP4-W4A16}
MODEL_DIR=${MODEL_DIR:-$HOME/models/Realtime1-mini-Thinker-NVFP4-W4A16}
command -v hf >/dev/null || { echo "download.sh needs the hf CLI: pip install -U huggingface_hub" >&2; exit 1; }
hf download "$REPO" --local-dir "$MODEL_DIR"
echo "download.sh: model in $MODEL_DIR"
