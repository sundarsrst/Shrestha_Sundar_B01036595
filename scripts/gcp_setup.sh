#!/bin/bash
# GCP Training Setup Script — COM748 MSc Project
# Run this ONCE on your local machine to create the GCP VM and bucket.
# Prerequisites: gcloud CLI installed and authenticated (gcloud auth login)

set -e

# ── Configuration ──────────────────────────────────────────────────────────────
PROJECT_ID="your-gcp-project-id"        # Replace with your GCP project ID
ZONE="us-central1-a"                    # T4 GPUs available here
VM_NAME="deepfake-music-vm"
BUCKET_NAME="com748-deepfake-music"     # Must be globally unique
MACHINE_TYPE="n1-standard-4"           # 4 vCPUs, 15GB RAM
GPU_TYPE="nvidia-tesla-t4"
DISK_SIZE="100GB"

# ── Step 1: Create GCS Bucket ──────────────────────────────────────────────────
echo "Creating GCS bucket: gs://${BUCKET_NAME}"
gcloud storage buckets create gs://${BUCKET_NAME} \
    --project=${PROJECT_ID} \
    --location=US-CENTRAL1 \
    --uniform-bucket-level-access 2>/dev/null || echo "Bucket already exists."

# ── Step 2: Create Deep Learning VM with T4 GPU ───────────────────────────────
echo "Creating VM: ${VM_NAME} with T4 GPU..."
gcloud compute instances create ${VM_NAME} \
    --project=${PROJECT_ID} \
    --zone=${ZONE} \
    --machine-type=${MACHINE_TYPE} \
    --accelerator="type=${GPU_TYPE},count=1" \
    --image-family="pytorch-latest-gpu" \
    --image-project="deeplearning-platform-release" \
    --boot-disk-size=${DISK_SIZE} \
    --boot-disk-type="pd-ssd" \
    --metadata="install-nvidia-driver=True" \
    --maintenance-policy=TERMINATE \
    --scopes="storage-full,compute-rw"

echo ""
echo "VM created. IMPORTANT: Remember to stop it when not in use!"
echo "Cost: ~\$0.35/hr with T4 GPU"
echo ""
echo "Next steps:"
echo "  1. Upload preprocessed data:  bash scripts/gcp_sync.sh upload"
echo "  2. SSH into VM:               gcloud compute ssh ${VM_NAME} --zone=${ZONE} -- -L 8888:localhost:8888"
echo "  3. Stop VM when done:         gcloud compute instances stop ${VM_NAME} --zone=${ZONE}"
