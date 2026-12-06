#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo "  OlfFormer-407 · NVIDIA A100 66-Hour Foundation Training Container"
echo "========================================================================"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
    echo "WARNING: nvidia-smi not found (running on CPU/MPS fallback)"
fi

mkdir -p "${OLF_OUT_DIR:-/workspace/outputs}" "${OLF_CACHE_DIR:-/workspace/cache}"

# Run resumable 4-stage pipeline (safe to restart after spot preemption — skips completed stages/folds!)
exec python3 -u /workspace/src/train_pipeline.py \
    --data-dir "${OLF_DATA_DIR:-/workspace/data_bundle}" \
    --out-dir "${OLF_OUT_DIR:-/workspace/outputs}" \
    --cache-dir "${OLF_CACHE_DIR:-/workspace/cache}" \
    "$@"
