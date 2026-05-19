#!/usr/bin/env bash
# Export the Docker image as a .tar.gz for Grand Challenge upload.
set -euo pipefail

OUTPUT="${1:-mama-synth-improved.tar.gz}"
docker save mama-synth-improved:latest | gzip > "$OUTPUT"
echo "Saved → $OUTPUT  ($(du -h "$OUTPUT" | cut -f1))"
