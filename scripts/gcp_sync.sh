#!/bin/bash
# Sync data and checkpoints between local machine and GCP.
# Usage:
#   bash scripts/gcp_sync.sh upload    — push processed data + code to GCP
#   bash scripts/gcp_sync.sh download  — pull checkpoints + metrics back to local

set -e

BUCKET="gs://com748-deepfake-music"
ACTION=${1:-upload}

case "$ACTION" in
  upload)
    echo "Uploading preprocessed spectrograms to GCP..."
    gcloud storage cp -r data/processed ${BUCKET}/data/processed
    echo "Uploading configs..."
    gcloud storage cp -r configs ${BUCKET}/configs
    echo "Upload complete. Start the VM and run training:"
    echo "  gcloud compute ssh deepfake-music-vm -- -L 8888:localhost:8888"
    ;;

  download)
    echo "Downloading checkpoints from GCP..."
    mkdir -p outputs/checkpoints outputs/metrics outputs/figures outputs/xai
    gcloud storage cp -r ${BUCKET}/outputs/checkpoints outputs/
    gcloud storage cp -r ${BUCKET}/outputs/metrics outputs/
    gcloud storage cp -r ${BUCKET}/outputs/xai outputs/ 2>/dev/null || true
    echo "Download complete. Checkpoints are in outputs/checkpoints/"
    ;;

  *)
    echo "Usage: bash scripts/gcp_sync.sh [upload|download]"
    exit 1
    ;;
esac
