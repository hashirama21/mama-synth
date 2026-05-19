#!/usr/bin/env bash
# Build the improved submission Docker image.
#
# Prerequisites:
#   1. Train: python -m training.train data.data_dir=/path/to/data
#   2. Export: python src/submission/submission-improved/export_weights.py \
#                  --checkpoint checkpoints/mama_synth/latest.pt \
#                  --config     checkpoints/mama_synth/config.yaml \
#                  --output     src/submission/submission-improved/models/
#   3. Run this script from the REPOSITORY ROOT.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MODELS_DIR="$REPO_ROOT/src/submission/submission-improved/models"

if [ ! -f "$MODELS_DIR/generator.pt" ]; then
    echo "ERROR: $MODELS_DIR/generator.pt not found."
    echo "       Run export_weights.py first."
    exit 1
fi
if [ ! -f "$MODELS_DIR/config.yaml" ]; then
    echo "ERROR: $MODELS_DIR/config.yaml not found."
    echo "       Run export_weights.py first."
    exit 1
fi

cd "$REPO_ROOT"
docker build \
    -f src/submission/submission-improved/Dockerfile \
    -t mama-synth-improved:latest \
    .
echo "Image built: mama-synth-improved:latest"