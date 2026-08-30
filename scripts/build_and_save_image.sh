#!/usr/bin/env bash
# Build the H100 GPU image and export it as a tar for platform upload.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-starnet:h100-final}"
OUT="${OUT:-$ROOT/../starnet_h100_final_image.tar}"

cd "$ROOT"
docker build -t "${IMAGE}" .
docker save -o "${OUT}" "${IMAGE}"
echo "Saved ${OUT}"
ls -lh "${OUT}"
