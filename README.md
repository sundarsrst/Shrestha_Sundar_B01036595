# DeepFake AI-Generated Music Detection Using Deep Learning with Explainable AI (XAI)

**COM748 MSc Research Project — Ulster University**  
**Author:** Sundar Shrestha (20075125) | **Supervisor:** Muhammad Altaf | **Submitted:** May 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Contributions](#2-research-contributions)
3. [Project Structure](#3-project-structure)
4. [Environment Setup](#4-environment-setup)
5. [Datasets](#5-datasets)
6. [Preprocessing Pipeline](#6-preprocessing-pipeline)
7. [Training](#7-training)
8. [Evaluation](#8-evaluation)
9. [XAI Analysis](#9-xai-analysis)
10. [Gradio Web App](#10-gradio-web-app)
11. [Cloud Infrastructure](#11-cloud-infrastructure)
12. [Key Results](#12-key-results)
13. [IEEE Report Status](#13-ieee-report-status)

---

## 1. Project Overview

This project builds a binary classifier that detects whether a piece of music is **Real** (human-performed) or **AI-Generated** (synthesised by models such as Suno, MusicGen, or AudioLDM2). Two deep learning architectures are compared:

| Model | Input | Backbone |
|-------|-------|----------|
| **CNN (ResNet-18)** | Mel-spectrogram `(128 × 431)` at 44.1 kHz | Pre-trained ImageNet ResNet-18 |
| **Transformer (Wav2Vec2)** | Raw waveform `80,000` samples at 16 kHz | `facebook/wav2vec2-base` |

The system goes beyond detection — it uses **Explainable AI (XAI)** to produce forensically interpretable evidence, targeting the 5–16 kHz frequency band where AI-generation artifacts are most prevalent (Deezer/ISMIR 2025).

---

## 2. Research Contributions

### 2.1 XAI Consistency Score
Cosine similarity between a Grad-CAM map and a SHAP attribution map on the same prediction. A high score means both methods agree on which spectral regions are diagnostic — a quantitative forensic trust signal. Implemented in `src/xai/visualizer.py`.

### 2.2 Explanation Stability Across Folds
Pairwise cosine similarity of Grad-CAM maps across all 5 fold checkpoints for the same audio sample. High stability = the model reliably attends to the same features regardless of training split. Computed in `scripts/xai_ood.py`.

### 2.3 CNN vs Transformer XAI Comparison
Head-to-head comparison of what each architecture attends to: CNN focuses on local spectral anomalies; Transformer captures global temporal patterns. XAI is the evidence rather than just accuracy numbers.

### 2.4 sr = 44,100 Hz Mel-Spectrograms
Training at CD-quality (Nyquist = 22,050 Hz) ensures the full 5–16 kHz AI artifact band is captured. Prior work using 16 kHz (Nyquist = 8,000 Hz) misses this band entirely.

---

## 3. Project Structure

```
COM748/
├── app/
│   ├── app.py                          # Gradio web UI entry point
│   └── inference.py                    # Ensemble inference + Grad-CAM pipeline
├── configs/
│   ├── base.yaml                       # Shared defaults (sr=44100, focal loss, etc.)
│   ├── cnn_resnet18.yaml               # ResNet-18 overrides
│   └── transformer_wav2vec2.yaml       # Wav2Vec2 overrides
├── notebooks/
│   ├── kaggle_training.ipynb           # ResNet-18 training kernel (Kaggle)
│   ├── kaggle_training_wav2vec2.ipynb  # Wav2Vec2 training kernel (Kaggle)
│   ├── kernel-metadata.json            # Kaggle push metadata
│   ├── 01_data_exploration.ipynb
│   ├── 02_spectrogram_analysis.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_xai_analysis.ipynb
├── scripts/
│   ├── gcp_preprocess.py               # GCP VM: audio → spectrogram .npy files
│   ├── gcp_waveform_preprocess.py      # GCP VM: audio → 16 kHz waveform .npy (Wav2Vec2)
│   ├── train.py                        # Local training entry point
│   ├── evaluate.py                     # Test-set evaluation
│   ├── explain.py                      # XAI on in-distribution test set
│   ├── xai_ood.py                      # XAI on OOD eval set (Suno vs Kevin MacLeod)
│   ├── ood_eval.py                     # OOD inference + metrics table
│   ├── download_data.py                # Dataset downloader (local)
│   ├── preprocess.py                   # Local preprocessing pipeline
│   ├── robustness_test.py              # Robustness under noise/compression
│   └── create_kaggle_dataset.py        # Upload processed data to Kaggle
├── src/
│   ├── data/
│   │   ├── preprocessing.py            # Audio → mel-spectrogram
│   │   ├── dataset.py                  # SpectrogramDataset, WaveformDataset
│   │   ├── splitter.py                 # Stratified K-Fold splits
│   │   ├── augmentation.py             # SpecAugment, noise, compression
│   │   └── downloaders/                # Per-dataset download scripts
│   ├── models/
│   │   ├── cnn/resnet_classifier.py    # ResNet-18 (1-channel input, custom head)
│   │   ├── transformer/wav2vec2_classifier.py  # Wav2Vec2 (mean pool → classifier)
│   │   └── model_factory.py
│   ├── training/
│   │   ├── trainer.py                  # Training loop (mixed precision, early stopping)
│   │   ├── kfold_runner.py             # Stratified 5-Fold orchestration
│   │   └── losses.py                   # Focal loss (gamma=2.0)
│   ├── xai/
│   │   ├── gradcam.py                  # Captum LayerGradCam for ResNet-18
│   │   ├── shap_explainer.py           # SHAP GradientExplainer (CPU-only)
│   │   └── visualizer.py               # Heatmap overlay + XAI Consistency Score
│   ├── evaluation/
│   │   ├── metrics.py                  # Accuracy, F1, AUC-ROC, confusion matrix
│   │   ├── xai_quality.py              # Insertion/Deletion AUC, faithfulness
│   │   └── robustness.py               # Eval under augmentation
│   └── utils/
│       ├── config.py                   # OmegaConf YAML loader
│       ├── checkpoint.py               # save/load checkpoint helpers
│       ├── logger.py
│       └── seed.py
├── data/                               # gitignored
│   ├── raw/                            # Downloaded source audio
│   ├── processed/
│   │   ├── spectrograms/               # .npy mel-spectrograms (sr=44100)
│   │   ├── waveforms_16k/              # .npy waveforms (sr=16000, for Wav2Vec2)
│   │   ├── metadata.csv                # filename, label, dataset_source, algorithm
│   │   └── splits/                     # fold_0_train.csv … fold_4_val.csv + test.csv
│   └── ood_eval/
│       ├── fake/                       # 17 Suno AI-generated songs (.mp3)
│       └── real/                       # 18 Kevin MacLeod royalty-free songs (.mp3)
├── outputs/                            # gitignored
│   ├── checkpoints/
│   │   └── v35/                        # resnet18_fold{0-4}_best.pt (5 × ~124 MB)
│   ├── xai/ood/                        # Grad-CAM PNGs, SHAP .npy, summary stats
│   └── ood_eval_results.csv
├── requirements.txt
└── .gitignore
```

---

## 4. Environment Setup

```bash
# Clone and enter project
git clone <repo-url> COM748
cd COM748
git checkout stage          # active development branch

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

**Python:** 3.11+ required  
**PyTorch:** 2.2.2 — CUDA / Apple MPS / CPU all supported  
**GPU:** 16 GB VRAM recommended for Wav2Vec2; ResNet-18 runs fine on 8 GB or Apple MPS

---

## 5. Datasets

### 5.1 Confirmed Training Dataset (v35 — 107,634 samples)

| Source | Label | Count | Notes |
|--------|-------|-------|-------|
| SONICS (fake split) | Fake | 49,074 | HuggingFace `awsaf49/sonics` |
| FakeMusicCaps (5 models) | Fake | 33,126 | MusicGen, AudioLDM2, MusicLDM, VampNet, Mustango |
| FMA Medium | Real | 25,434 | Royalty-free, genre-balanced |
| SONICS (real split) | Real | 449 | YouTube links; ~10% survival due to link decay |
| **Total** | | **107,634** | Real 24% / Fake 76% — handled by focal loss γ=2.0 |

> **SingFake excluded:** `BillGPT/singfake` does not exist on HuggingFace as of April 2026. Use `--skip-singfake` on all preprocessing scripts.

### 5.2 OOD Evaluation Set (35 samples — gitignored)

Located at `data/ood_eval/`:
- `fake/` — 17 Suno AI-generated songs (from SONICS OOD split)
- `real/` — 18 Kevin MacLeod royalty-free tracks (incompetech.com, Creative Commons)

These were **never seen during training** — they test true cross-domain generalisation.

### 5.3 Storage Locations

| Location | Path | Purpose |
|----------|------|---------|
| GCS bucket | `gs://com748-deepfake-music/spectrograms_44100/` | Source of truth |
| Kaggle dataset | `sundarsrst/com748-deepfake-music-spectrograms` v35 | Training on Kaggle |
| Local (gitignored) | `data/processed/spectrograms/` | Local inference / XAI |

### 5.4 Kaggle Dataset Layout (auto-extracted by Kaggle)

```
/kaggle/input/com748-deepfake-music-spectrograms/com748_v35_spectrograms/
├── spectrograms/           # 107,634 float32 .npy files
├── metadata.csv            # filename, label, dataset_source, algorithm
└── splits/
    ├── fold_0_train.csv
    ├── fold_0_val.csv
    ├── ...
    ├── fold_4_val.csv
    └── test.csv
```

---

## 6. Preprocessing Pipeline

All preprocessing was run on the **GCP VM** (`com748-preprocess`, `europe-west2-b`).

### 6.1 Mel-Spectrogram Preprocessing (ResNet-18)

```bash
# SSH into GCP VM first
gcloud compute ssh com748-preprocess --zone=europe-west2-b --project=com748

# Run preprocessing (outputs to GCS bucket)
python scripts/gcp_preprocess.py \
    --bucket com748-deepfake-music \
    --skip-singfake
```

**Pipeline per audio file:**
1. Load with librosa at native SR
2. Resample to **44,100 Hz** mono
3. Trim silence (`librosa.effects.trim`, top_db=20)
4. Pad/truncate to exactly 5 seconds (220,500 samples)
5. Mel-spectrogram: 128 mels, n_fft=2048, hop_length=512 → shape **(128, 431)**
6. Log-compress (`power_to_db`)
7. Per-spectrogram normalisation (zero mean, unit variance)
8. Save as float32 `.npy`

**Frequency coverage:** 0–22,050 Hz | AI artifact band = mel bins 82–118 (5–16 kHz)

### 6.2 Waveform Preprocessing (Wav2Vec2 — pending)

```bash
# On GCP VM
python scripts/gcp_waveform_preprocess.py \
    --bucket com748-deepfake-music \
    --skip-singfake
```

**Pipeline:** Load → resample to **16,000 Hz** → trim → pad/truncate to 5 s (80,000 samples) → save float32 `.npy`

---

## 7. Training

### 7.1 v35 Configuration

```yaml
# Key values from configs/base.yaml + cnn_resnet18.yaml
data:
  sample_rate: 44100
  n_mels: 128
  n_fft: 2048
  hop_length: 512
  duration_seconds: 5

training:
  learning_rate: 5.0e-5
  warmup_epochs: 3
  early_stopping_patience: 10
  use_focal_loss: true
  focal_gamma: 2.0        # handles 76% fake / 24% real imbalance
  mixup_alpha: 0.2
  k_folds: 5

model:                    # cnn_resnet18.yaml
  freeze_layers: 2        # freeze layer1 + layer2 (ImageNet features)
  dropout: 0.3
```

### 7.2 Training on Kaggle (recommended — free T4 GPU)

```bash
# Push notebook to existing kernel (never create new kernels)
.venv/bin/kaggle kernels push -p notebooks/

# Monitor progress
.venv/bin/kaggle kernels status sundarsrst/com748-deepfake-training

# Download checkpoints after training completes
.venv/bin/kaggle kernels output sundarsrst/com748-deepfake-training
# → move downloaded .pt files to outputs/checkpoints/v39/
```

**Kernel slug:** `sundarsrst/com748-deepfake-training`  
**Dataset slug:** `sundarsrst/com748-deepfake-music-spectrograms` (v35 — spectrograms used for training)  
**Kaggle config:** `notebooks/kernel-metadata.json`

### 7.3 Local Training (debug / smoke test only)

```bash
# 2-epoch debug run — verifies pipeline before pushing to Kaggle
.venv/bin/python scripts/train.py --config configs/cnn_resnet18.yaml --debug

# Full local run (requires preprocessed spectrograms in data/processed/)
.venv/bin/python scripts/train.py --config configs/cnn_resnet18.yaml
```

### 7.4 Training Status

| Model | Version | val_F1 | Checkpoints |
|-------|---------|--------|-------------|
| ResNet-18 | v35 | ~0.999 (in-dist) | ✅ `outputs/checkpoints/v39/` (5 folds) |
| Wav2Vec2 | v35 | pending | ⏳ Needs `waveforms_16k/` dataset (run GCP VM first) |

---

## 8. Evaluation

### 8.1 In-Distribution Test Set

```bash
.venv/bin/python scripts/evaluate.py \
  --config configs/cnn_resnet18.yaml \
  --checkpoint outputs/checkpoints/v39/resnet18_fold0_best.pt
```

### 8.2 OOD Evaluation

```bash
.venv/bin/python scripts/ood_eval.py \
  --v39-ckpt outputs/checkpoints/v39 \
  --ood-dir data/ood_eval

# Results saved to outputs/ood_eval_results.csv
```

**v35 OOD Results:**

| Group | N | Detected | F1 | Avg confidence |
|-------|---|----------|----|----------------|
| Suno (fake) | 17 | 4 / 17 | 0.381 | 0.813 (detected) / 0.190 (missed) |
| Kevin MacLeod (real) | 18 | 18 / 18 | — | 0.194 (avg p_fake) |

**Root cause of OOD gap:** Trained on SONICS/FakeMusicCaps artifacts (Udio, MusicGen, AudioLDM2). Suno uses a different architecture with a distinct spectral fingerprint — the model is dataset-biased, which is itself a key finding.

---

## 9. XAI Analysis

### 9.1 In-Distribution XAI

```bash
.venv/bin/python scripts/explain.py \
  --config configs/cnn_resnet18.yaml \
  --checkpoint outputs/checkpoints/v39/resnet18_fold0_best.pt \
  --n_samples 50

# Outputs to outputs/xai/:
#   gradcam_XXXX.png         — heatmap overlay
#   shap_XXXX.npy            — raw SHAP values
#   consistency_scores.npy   — XAI Consistency Score per sample
```

> **SHAP on Apple Silicon:** `GradientExplainer` must run on CPU — MPS causes a `BackwardHookFunctionBackward view inplace` error. This is handled automatically.

### 9.2 OOD XAI Analysis

```bash
# Fast: Grad-CAM only (~2 min for 35 samples)
.venv/bin/python scripts/xai_ood.py \
  --v39-ckpt outputs/checkpoints/v39 \
  --skip-shap

# Full: Grad-CAM + SHAP + XAI Consistency Score (~15 min)
.venv/bin/python scripts/xai_ood.py \
  --v39-ckpt outputs/checkpoints/v39 \
  --n-shap-bg 30
```

**Outputs saved to `outputs/xai/ood/`:**

| File | Description |
|------|-------------|
| `gradcam_<name>.png` | Grad-CAM + spectrogram + frequency attribution profile |
| `comparison_grid.png` | Detected vs missed Suno songs side-by-side |
| `freq_band_analysis.png` | 5–16 kHz attribution bar chart per song |
| `stability_heatmap.png` | 5×5 cross-fold cosine similarity matrix |
| `xai_ood_results.csv` | Per-sample XAI metrics |
| `xai_summary.txt` | Narrative summary for the IEEE paper |

**Key XAI Results (v39 ResNet-18, OOD set):**

| Metric | Detected Suno | Missed Suno | Real (Kevin) |
|--------|:------------:|:-----------:|:------------:|
| XAI Consistency Score (Grad-CAM ↔ SHAP) | **0.489 ± 0.098** | 0.037 ± 0.093 | 0.115 ± 0.144 |
| Fold Stability (5-fold Grad-CAM agreement) | **0.797 ± 0.149** | 0.149 ± 0.304 | 0.182 ± 0.322 |
| 5–16 kHz Attribution Fraction | **0.183 ± 0.036** | 0.097 ± 0.228 | 0.171 ± 0.222 |
| Cross-fold aggregate similarity | **0.921** | — | — |

---

## 10. Gradio Web App

### 10.1 Start the App

```bash
# Must run from project root (not from app/ subdirectory)
cd /path/to/COM748
.venv/bin/python app/app.py
# → http://localhost:7860
```

### 10.2 Features

- Upload WAV / MP3 / FLAC
- Select model: **CNN (ResNet-18)** or **Transformer (Wav2Vec2)**
- Output: confidence bars (AI-Generated vs Real) + Grad-CAM heatmap + plain-English explanation
- Built-in examples: 2 Suno fake + 2 Kevin MacLeod real (from `data/ood_eval/`)

### 10.3 Stop a Background Instance

```bash
kill $(lsof -t -i :7860)
```

### 10.4 Notes

- The Wav2Vec2 option shows a graceful error until its checkpoints exist
- The app runs a 5-fold ensemble: all 5 checkpoints loaded, logits averaged, then sigmoid applied once
- Grad-CAM uses fold 0 (representative model)

---

## 11. Cloud Infrastructure

### 11.1 GCP VM (Preprocessing Only)

| Property | Value |
|----------|-------|
| Name | `com748-preprocess` |
| Zone | `europe-west2-b` |
| Project | `com748` |
| Machine type | n2-standard-8 |
| Cost | ~$0.42/hr — **stop after every session** |

```bash
# SSH
gcloud compute ssh com748-preprocess --zone=europe-west2-b --project=com748

# Start / Stop
gcloud compute instances start com748-preprocess --zone=europe-west2-b --project=com748
gcloud compute instances stop  com748-preprocess --zone=europe-west2-b --project=com748
```

**Kaggle CLI on VM:**
```bash
source /opt/preprocess_env/bin/activate
kaggle datasets version -p /data/kaggle_upload -m "v36 waveforms_16k"
```

### 11.2 GCS Bucket

```
gs://com748-deepfake-music/
└── spectrograms_44100/     # 107k .npy files + metadata.csv + splits/
```

### 11.3 Kaggle Resources

| Resource | Slug |
|----------|------|
| Training kernel | `sundarsrst/com748-deepfake-training` |
| Wav2Vec2 dataset (pending) | upload `waveforms_16k/` as new dataset version |
| Spectrogram dataset v35 | `sundarsrst/com748-deepfake-music-spectrograms` |

**Kaggle CLI (always use project `.venv`):**
```bash
.venv/bin/kaggle kernels push -p notebooks/
.venv/bin/kaggle kernels status sundarsrst/com748-deepfake-training
.venv/bin/kaggle kernels output sundarsrst/com748-deepfake-training
```

**Kaggle credentials:** `~/.kaggle/kaggle.json` (both local and VM)

### 11.4 MLflow

```bash
mlflow ui --port 5000
# → http://localhost:5000
```

---

## 12. Key Results

### ResNet-18 v39 Performance (Final)

| Dataset | F1 | Precision | Recall | Accuracy |
|---------|-----|-----------|--------|----------|
| In-distribution val (5-fold CV) | 0.9991 ± 0.0001 | — | — | — |
| Held-out test set (N=10,764) | 0.9993 | 0.9987 | 0.9999 | 99.9% |
| OOD — Suno fake | 0.381 | 1.000 | 0.235 | 23.5% |
| OOD — Kevin MacLeod real | — | 1.000 | — | 100% |

### XAI Summary

| Finding | Value |
|---------|-------|
| Cross-fold Grad-CAM stability (aggregate) | **0.921** |
| XAI Consistency Score — detected songs | **0.489 ± 0.098** |
| XAI Consistency Score — missed songs | **0.037 ± 0.093** |
| 5–16 kHz attribution — detected songs | **18.3%** of total Grad-CAM energy |
| Fold stability — detected vs missed | **0.797 vs 0.149** |

---

## 13. IEEE Report Status

| Section | Status |
|---------|--------|
| Abstract | ✅ Complete |
| I. Introduction | ✅ Complete |
| II. Literature Review | ✅ Complete |
| III. Methodology | ✅ Complete |
| IV. Results | ✅ Complete |
| V. Discussion | ✅ Complete |
| VI. Conclusion | ✅ Complete |

**Format:** IEEE double-column · 8 pages · 31 references  
**Submitted:** May 2026 (resubmission) · Supervisor: Muhammad Altaf

---

## References

1. Rahman et al., "SONICS: Synthetic Or Not — Identifying Counterfeit Songs," ICLR 2025.
2. Comanducci et al., "FakeMusicCaps," arXiv:2409.10684, 2024.
3. "Detecting Machine-Generated Music with Explainability," arXiv:2412.13421, 2024.
4. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localisation," ICCV 2017.
5. Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS 2017.
6. Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," NeurIPS 2020.
7. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
8. Défossez et al., "High Fidelity Neural Audio Compression," arXiv:2210.13438, 2022.
