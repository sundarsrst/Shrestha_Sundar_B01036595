#!/bin/bash
# Run this INSIDE the GCP VM after SSH-ing in.
# Sets up the repo and kicks off training.

set -e

BUCKET="gs://com748-deepfake-music"
REPO="https://github.com/sundarsrst/COM748.git"   # Update if needed

# ── Clone or pull latest code ─────────────────────────────────────────────────
if [ ! -d "COM748" ]; then
    git clone ${REPO} COM748
fi
cd COM748
git pull origin stage

# ── Virtual environment ───────────────────────────────────────────────────────
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -q

# ── Pull preprocessed data from GCS ──────────────────────────────────────────
mkdir -p data/processed outputs/checkpoints
gcloud storage cp -r ${BUCKET}/data/processed data/
gcloud storage cp -r ${BUCKET}/configs ./ 2>/dev/null || true

# ── Verify GPU ────────────────────────────────────────────────────────────────
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

# ── Train CNN (ResNet-18) — run inside tmux for long sessions ─────────────────
echo ""
echo "Starting CNN training. Use tmux to keep alive if SSH disconnects:"
echo "  tmux new -s training"
echo "  source .venv/bin/activate && python scripts/train.py --config configs/cnn_resnet18.yaml"
echo ""
echo "After training, push checkpoints back:"
echo "  gcloud storage cp -r outputs/checkpoints gs://com748-deepfake-music/outputs/"
echo "  gcloud storage cp -r outputs/metrics gs://com748-deepfake-music/outputs/"
