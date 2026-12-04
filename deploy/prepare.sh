#!/bin/sh
# Puts our LoRA adapter (runs/ft_v3/final, 108 MB, not in git) where the Dockerfile expects it: models/ft_v3.
#   ./deploy/prepare.sh [ADAPTER_DIR]
set -e
cd "$(dirname "$0")/.."
SRC=${1:-runs/ft_v3/final}
[ -f "$SRC/adapter_model.safetensors" ] || { echo "adapter not found in $SRC (copy runs/ft_v3/final from the training server)"; exit 1; }
mkdir -p models/ft_v3
cp -l "$SRC"/* models/ft_v3/ 2>/dev/null || cp "$SRC"/* models/ft_v3/
ls -la models/ft_v3
