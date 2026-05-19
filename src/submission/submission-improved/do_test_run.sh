#!/usr/bin/env bash
# Run a local test of the improved submission container.
#
# Place a test .mha slice at:
#   src/submission/submission-improved/test/input/images/pre-contrast-dce-mri-slice-breast/
#
# Usage:
#   ./do_test_run.sh              # GPU (default)
#   USE_GPU=0 ./do_test_run.sh   # CPU-only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_IN="$SCRIPT_DIR/test/input"
TEST_OUT="$SCRIPT_DIR/test/output"

mkdir -p "$TEST_OUT"

USE_GPU="${USE_GPU:-1}"
if [ "$USE_GPU" = "1" ]; then
    GPU_FLAGS="--gpus all"
else
    GPU_FLAGS=""
    echo "Running in CPU-only mode (USE_GPU=0)"
fi

docker run --rm \
    $GPU_FLAGS \
    -v "$TEST_IN":/input:ro \
    -v "$TEST_OUT":/output \
    mama-synth-improved:latest

echo ""
echo "Output written to: $TEST_OUT"
find "$TEST_OUT" -name "*.mha" | while read f; do
    echo "  $f"
done
