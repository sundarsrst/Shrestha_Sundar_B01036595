#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Download v36 ResNet-18 checkpoints from Kaggle kernel output.
# Run this once `kaggle kernels status` shows "complete".
#
# Usage:
#   bash scripts/download_v36_checkpoints.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

KAGGLE=".venv/bin/kaggle"
SLUG="sundarsrst/com748-deepfake-training"
DEST="/tmp/kaggle_v36_output"
CKPT_DIR="outputs/checkpoints/v36"

echo "=== Downloading Kaggle kernel output ==="
$KAGGLE kernels output "$SLUG" -p "$DEST"

echo ""
echo "=== Files downloaded ==="
ls -lh "$DEST"/

# Kaggle kernel saves checkpoints inside the output zip as:
#   outputs/checkpoints/resnet18_fold{0..4}_best.pt
# (the train.py script writes to outputs/checkpoints/ relative to /kaggle/working)
mkdir -p "$CKPT_DIR"

if ls "$DEST"/outputs/checkpoints/resnet18_fold*_best.pt 1>/dev/null 2>&1; then
    echo ""
    echo "=== Copying checkpoints to $CKPT_DIR ==="
    cp "$DEST"/outputs/checkpoints/resnet18_fold*_best.pt "$CKPT_DIR"/
    echo "Checkpoints copied:"
    ls -lh "$CKPT_DIR"/
else
    echo ""
    echo "WARNING: Expected checkpoint files not found at $DEST/outputs/checkpoints/"
    echo "Contents of $DEST:"
    find "$DEST" -type f | head -30
    echo ""
    echo "Try manually extracting from the zip and placing files in $CKPT_DIR/"
    exit 1
fi

echo ""
echo "=== v36 checkpoints ready ==="
echo "Next steps:"
echo "  1. OOD eval:  python scripts/ood_eval.py --v35-ckpt outputs/checkpoints/v35 --v36-ckpt outputs/checkpoints/v36"
echo "  2. XAI:       python scripts/xai_ood.py   (auto-detects v36)"
echo "  3. App uses v36 automatically (inference.py prefers v36 over v35)"
