#!/bin/bash
# COM748 — GCP CPU Preprocessing Setup
# Creates a VM in europe-west2 (London), downloads raw audio, runs parallel
# preprocessing at sr=44100, uploads results to GCS, keeps raw audio on disk.
#
# Cost estimate:
#   n2-standard-8 @ europe-west2: ~$0.42/h × 3h = ~$1.26
#   250GB pd-ssd disk:            ~$0.17/GB/month → negligible for 1 day
#   GCS bucket storage:           ~$0.02/GB/month → negligible
#   TOTAL: ~$2-3 for the full preprocessing job
#
# Prerequisites (already done on your Mac):
#   gcloud auth login && gcloud auth application-default login
#   ~/.kaggle/kaggle.json must exist
#
# Usage:
#   bash scripts/gcp_preprocess_setup.sh

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
PROJECT_ID="com748"
ZONE="europe-west2-b"            # London — nearest to user
REGION="europe-west2"
VM_NAME="com748-preprocess"
MACHINE_TYPE="n2-standard-8"    # 8 vCPU, 32 GB RAM — ~$0.42/h in europe-west2
DISK_SIZE="250GB"                # SONICS 30GB + FMA 7.2GB + FMC 1GB + output 28GB + buffer
DISK_TYPE="pd-ssd"               # SSD for fast MP3 read + NPY write I/O
BUCKET="com748-deepfake-music"   # GCS bucket — must be globally unique; update if taken
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KAGGLE_JSON="$HOME/.kaggle/kaggle.json"

# ── Pre-flight checks ─────────────────────────────────────────────────────────
echo ""
echo "=============================================="
echo "  COM748 GCP Preprocessing Setup"
echo "  Project : $PROJECT_ID"
echo "  VM      : $VM_NAME ($MACHINE_TYPE)"
echo "  Zone    : $ZONE (London)"
echo "  Disk    : $DISK_SIZE $DISK_TYPE"
echo "  Bucket  : gs://$BUCKET"
echo "=============================================="
echo ""

if [ ! -f "$KAGGLE_JSON" ]; then
    echo "ERROR: $KAGGLE_JSON not found."
    echo "Download from https://www.kaggle.com/settings → API → Create New Token"
    exit 1
fi

export PATH="$PATH:/opt/homebrew/bin"

# Verify auth
ACTIVE_ACCOUNT=$(gcloud config get-value account 2>/dev/null)
if [ -z "$ACTIVE_ACCOUNT" ]; then
    echo "ERROR: Not authenticated. Run: gcloud auth login"
    exit 1
fi
echo "Authenticated as: $ACTIVE_ACCOUNT"
gcloud config set project "$PROJECT_ID" --quiet

# ── Step 1: Enable APIs ───────────────────────────────────────────────────────
echo ""
echo "[1/5] Enabling Compute + Storage APIs..."
gcloud services enable compute.googleapis.com storage.googleapis.com \
    --project="$PROJECT_ID" --quiet
echo "  Done."

# ── Step 2: Create GCS bucket ─────────────────────────────────────────────────
echo ""
echo "[2/5] Creating GCS bucket gs://$BUCKET ..."
gcloud storage buckets create "gs://$BUCKET" \
    --project="$PROJECT_ID" \
    --location="$REGION" \
    --uniform-bucket-level-access \
    --quiet 2>/dev/null \
    && echo "  Created." \
    || echo "  Already exists — continuing."

# ── Step 3: Create VM ─────────────────────────────────────────────────────────
echo ""
echo "[3/5] Creating VM $VM_NAME in $ZONE..."

# Check if VM already exists
if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" &>/dev/null; then
    VM_STATUS=$(gcloud compute instances describe "$VM_NAME" --zone="$ZONE" \
        --project="$PROJECT_ID" --format='value(status)')
    echo "  VM already exists (status: $VM_STATUS)"
    if [ "$VM_STATUS" != "RUNNING" ]; then
        echo "  Starting VM..."
        gcloud compute instances start "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --quiet
        sleep 20
    fi
else
    gcloud compute instances create "$VM_NAME" \
        --project="$PROJECT_ID" \
        --zone="$ZONE" \
        --machine-type="$MACHINE_TYPE" \
        --image-family="debian-12" \
        --image-project="debian-cloud" \
        --boot-disk-size="$DISK_SIZE" \
        --boot-disk-type="$DISK_TYPE" \
        --scopes="storage-full,compute-rw" \
        --quiet
    echo "  VM created. Waiting 30s for boot..."
    sleep 30
fi

# ── Step 4: Upload files ──────────────────────────────────────────────────────
echo ""
echo "[4/5] Uploading credentials and preprocessing script..."

gcloud compute scp "$KAGGLE_JSON" "${VM_NAME}:/tmp/kaggle.json" \
    --zone="$ZONE" --project="$PROJECT_ID" --quiet
echo "  Uploaded kaggle.json"

gcloud compute scp "${SCRIPT_DIR}/gcp_preprocess.py" \
    "${VM_NAME}:/tmp/gcp_preprocess.py" \
    --zone="$ZONE" --project="$PROJECT_ID" --quiet
echo "  Uploaded gcp_preprocess.py"

# ── Step 5: Install deps + start preprocessing (detached with nohup) ──────────
echo ""
echo "[5/5] Installing dependencies and starting preprocessing..."

# This runs as a detached nohup process — safe to close terminal after this
gcloud compute ssh "$VM_NAME" \
    --zone="$ZONE" \
    --project="$PROJECT_ID" \
    --quiet \
    -- << 'REMOTE'
set -e

# Install system dependencies
echo "[VM] Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y -q python3-pip python3-venv ffmpeg libsndfile1 libsox-fmt-all

# Create venv
python3 -m venv /opt/preprocess_env
source /opt/preprocess_env/bin/activate

# Install Python packages
pip install -q --upgrade pip
pip install -q \
    librosa==0.10.2 \
    tqdm \
    pandas \
    numpy \
    soundfile \
    requests \
    scikit-learn \
    kaggle

# Set up Kaggle credentials
mkdir -p ~/.kaggle
cp /tmp/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Create data directories
sudo mkdir -p /data/spectrograms_44100 /data/raw_audio
sudo chown -R $(whoami) /data

echo "[VM] Dependencies installed. Starting preprocessing as background job..."

# Start preprocessing detached — safe to disconnect SSH
nohup /opt/preprocess_env/bin/python3 /tmp/gcp_preprocess.py \
    --out-dir /data/spectrograms_44100 \
    --raw-dir /data/raw_audio \
    --workers 8 \
    --bucket com748-deepfake-music \
    > /data/preprocess.log 2>&1 &

echo "[VM] PID $! — preprocessing running in background"
echo "[VM] Log: tail -f /data/preprocess.log"
REMOTE

echo ""
echo "=============================================="
echo "  Preprocessing is running on the VM!"
echo "=============================================="
echo ""
echo "  Monitor progress (SSH in and tail log):"
echo "    gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
echo "    tail -f /data/preprocess.log"
echo ""
echo "  Quick status check (run locally):"
echo "    gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'tail -20 /data/preprocess.log'"
echo ""
echo "  IMPORTANT — Stop VM when done to avoid charges (~\$0.42/h):"
echo "    gcloud compute instances stop $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
echo ""
echo "  After preprocessing completes, results will be in:"
echo "    GCS: gs://$BUCKET/spectrograms_44100/"
echo "    VM:  /data/spectrograms_44100/  (kept — raw audio in /data/raw_audio/)"
echo ""
echo "  To create Kaggle dataset from GCS output:"
echo "    bash scripts/gcp_sync.sh download-spectrograms"
echo ""
