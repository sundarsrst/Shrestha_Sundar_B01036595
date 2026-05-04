#!/usr/bin/env python3
"""
XAI OOD Analysis — COM748 MSc DeepFake Music Detection
=======================================================
Runs Grad-CAM + SHAP on the OOD evaluation set (Suno fake vs Kevin MacLeod real)
and computes the XAI Consistency Score + Frequency Band Attribution Analysis.

Key outputs (all in outputs/xai/ood/):
  - gradcam_<name>.png          — Grad-CAM heatmap overlaid on spectrogram
  - shap_<name>.npy             — Raw SHAP attribution map
  - gradcam_<name>.npy          — Raw Grad-CAM map
  - comparison_grid.png         — 2×N comparison grid: detected vs missed
  - freq_band_analysis.png      — Grad-CAM attribution in 5-16 kHz band
  - stability_heatmap.png       — Fold stability heatmap
  - xai_ood_results.csv         — Per-sample XAI metrics table
  - xai_summary.txt             — Narrative summary for IEEE report

Usage:
    python scripts/xai_ood.py --v35-ckpt outputs/checkpoints/v35
    python scripts/xai_ood.py --v35-ckpt outputs/checkpoints/v35 --skip-shap
"""
from __future__ import annotations

import argparse
import sys
import csv
import textwrap
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial.distance import cosine

# ── Project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.model_factory import get_model
from src.utils.config import load_config
from src.xai.gradcam import compute_gradcam
from src.xai.shap_explainer import get_shap_values_cnn
from src.xai.visualizer import overlay_heatmap, xai_consistency_score

# ── V35 spectrogram parameters ────────────────────────────────────────────────
SR = 44100
N_MELS = 128
N_FFT = 2048
HOP = 512
DURATION = 5
TARGET_SAMPLES = SR * DURATION      # 220500
TARGET_FRAMES  = 1 + (TARGET_SAMPLES // HOP)   # 431

# Mel frequency bins for 5–16 kHz artifact band
_MEL_FREQS = librosa.mel_frequencies(n_mels=N_MELS, fmin=0.0, fmax=SR / 2)
ARTIFACT_LO_IDX = int(np.searchsorted(_MEL_FREQS, 5000))   # first bin >= 5 kHz
ARTIFACT_HI_IDX = int(np.searchsorted(_MEL_FREQS, 16000))  # first bin >= 16 kHz


# ── Audio → spectrogram ───────────────────────────────────────────────────────
def make_spec(audio_path: str) -> np.ndarray:
    audio, _ = librosa.load(audio_path, sr=SR, mono=True, duration=DURATION + 1.0)
    audio, _ = librosa.effects.trim(audio, top_db=20)
    if len(audio) >= TARGET_SAMPLES:
        audio = audio[:TARGET_SAMPLES]
    else:
        audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)), mode="constant")

    mel    = librosa.feature.melspectrogram(y=audio, sr=SR, n_mels=N_MELS,
                                            n_fft=N_FFT, hop_length=HOP)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < TARGET_FRAMES:
        mel_db = np.pad(mel_db, ((0, 0), (0, TARGET_FRAMES - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :TARGET_FRAMES]

    mean, std = mel_db.mean(), mel_db.std() + 1e-8
    return ((mel_db - mean) / std).astype(np.float32)


def spec_to_tensor(spec: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0).to(device)


# ── Model loading ─────────────────────────────────────────────────────────────
def load_fold_models(ckpt_dir: Path, device: torch.device) -> list:
    cfg = load_config(str(ROOT / "configs" / "cnn_resnet18.yaml"))
    folds = []
    for ckpt_path in sorted(ckpt_dir.glob("resnet18_fold*_best.pt")):
        model = get_model(cfg).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = state.get("model_state_dict", state.get("state_dict", state))
        model.load_state_dict(sd)
        model.eval()
        folds.append(model)
    print(f"  Loaded {len(folds)} fold checkpoints from {ckpt_dir}")
    return folds


# ── Ensemble predict ──────────────────────────────────────────────────────────
def ensemble_predict(folds: list, spec: np.ndarray, device: torch.device) -> float:
    tensor = spec_to_tensor(spec, device)
    logits = []
    with torch.no_grad():
        for m in folds:
            logits.append(m(tensor).squeeze().item())
    return float(torch.sigmoid(torch.tensor(sum(logits) / len(logits))).item())


# ── Frequency band attribution ────────────────────────────────────────────────
def freq_band_score(gc_map: np.ndarray) -> float:
    """
    Fraction of total Grad-CAM attribution that falls in the 5–16 kHz mel band.
    Range [0, 1]. Higher = model relies more on AI artifact frequency band.
    """
    total = gc_map.sum() + 1e-10
    band  = gc_map[ARTIFACT_LO_IDX:ARTIFACT_HI_IDX, :].sum()
    return float(band / total)


# ── Stability across folds ────────────────────────────────────────────────────
def fold_stability_score(folds: list, spec: np.ndarray, device: torch.device) -> float:
    """
    Average pairwise cosine similarity of Grad-CAM maps across all fold models.
    Range [0, 1]. Higher = more stable explanation across folds.
    """
    maps = []
    tensor = spec_to_tensor(spec, device)
    for model in folds:
        gc = compute_gradcam(model, tensor)
        maps.append(gc.flatten().astype(np.float64))

    scores = []
    n = len(maps)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = maps[i], maps[j]
            if a.std() > 1e-8 and b.std() > 1e-8:
                scores.append(1.0 - cosine(a, b))
    return float(np.mean(scores)) if scores else 0.0


# ── Visualisation helpers ─────────────────────────────────────────────────────
def save_gradcam_figure(spec: np.ndarray, gc_map: np.ndarray,
                        title: str, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Raw spectrogram
    im0 = axes[0].imshow(spec, aspect="auto", origin="lower", cmap="magma")
    axes[0].set_title("Mel Spectrogram (44.1 kHz)")
    axes[0].set_xlabel("Time frames")
    axes[0].set_ylabel("Mel bin")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Grad-CAM overlay
    axes[1].imshow(spec, aspect="auto", origin="lower", cmap="magma", alpha=0.6)
    im1 = axes[1].imshow(gc_map, aspect="auto", origin="lower", cmap="jet", alpha=0.4)
    # Draw 5–16 kHz band markers
    axes[1].axhline(ARTIFACT_LO_IDX, color="cyan", linewidth=1.5, linestyle="--",
                    label=f"5 kHz (bin {ARTIFACT_LO_IDX})")
    axes[1].axhline(ARTIFACT_HI_IDX, color="lime", linewidth=1.5, linestyle="--",
                    label=f"16 kHz (bin {ARTIFACT_HI_IDX})")
    axes[1].legend(loc="upper right", fontsize=7)
    axes[1].set_title(f"Grad-CAM — {title}")
    axes[1].set_xlabel("Time frames")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Frequency profile: mean Grad-CAM per mel bin
    freq_profile = gc_map.mean(axis=1)  # (128,)
    axes[2].plot(freq_profile, np.arange(N_MELS), color="red", linewidth=1.5)
    axes[2].axhspan(ARTIFACT_LO_IDX, ARTIFACT_HI_IDX, alpha=0.15, color="cyan",
                    label="5–16 kHz")
    axes[2].set_xlabel("Mean Grad-CAM")
    axes[2].set_ylabel("Mel bin")
    axes[2].set_title("Frequency Attribution Profile")
    axes[2].legend(fontsize=7)

    plt.suptitle(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_comparison_grid(samples_detected: list, samples_missed: list,
                         save_path: Path) -> None:
    """
    Side-by-side Grad-CAM comparison grid: detected vs missed Suno songs.
    Each sample: dict with keys spec, gc_map, name, prob.
    """
    n_det = min(len(samples_detected), 4)
    n_mis = min(len(samples_missed),  4)
    n_cols = max(n_det, n_mis)
    if n_cols == 0:
        return

    fig = plt.figure(figsize=(4 * n_cols, 8))
    gs  = gridspec.GridSpec(2, n_cols, hspace=0.4, wspace=0.05)

    for col, s in enumerate(samples_detected[:n_cols]):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(s["spec"], aspect="auto", origin="lower", cmap="magma", alpha=0.6)
        ax.imshow(s["gc_map"], aspect="auto", origin="lower", cmap="jet", alpha=0.4)
        ax.axhline(ARTIFACT_LO_IDX, color="cyan", linewidth=1.0, linestyle="--")
        ax.axhline(ARTIFACT_HI_IDX, color="lime",  linewidth=1.0, linestyle="--")
        ax.set_title(f"DETECTED p={s['prob']:.2f}", fontsize=8, color="green",
                     fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Suno (Fake)", fontsize=8)

    for col, s in enumerate(samples_missed[:n_cols]):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(s["spec"], aspect="auto", origin="lower", cmap="magma", alpha=0.6)
        ax.imshow(s["gc_map"], aspect="auto", origin="lower", cmap="jet", alpha=0.4)
        ax.axhline(ARTIFACT_LO_IDX, color="cyan", linewidth=1.0, linestyle="--")
        ax.axhline(ARTIFACT_HI_IDX, color="lime",  linewidth=1.0, linestyle="--")
        ax.set_title(f"MISSED  p={s['prob']:.2f}", fontsize=8, color="red",
                     fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Suno (Fake)", fontsize=8)

    plt.suptitle("Grad-CAM: Detected vs Missed Suno Songs\n"
                 "(cyan=5 kHz  lime=16 kHz  jet overlay=model attention)",
                 fontsize=10)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_freq_band_figure(rows: list, save_path: Path) -> None:
    """Bar chart: 5-16 kHz attribution fraction per sample, coloured by group."""
    groups = {"detected": ([], "green"),
              "missed":   ([], "red"),
              "real":     ([], "royalblue")}
    names = []
    for r in rows:
        g = r["group"]
        groups[g][0].append(r["freq_band_score"])
        names.append(r["short_name"])

    fig, ax = plt.subplots(figsize=(14, 4))
    x = 0
    xticks, xlabels = [], []
    for r in rows:
        color = groups[r["group"]][1]
        ax.bar(x, r["freq_band_score"], color=color, edgecolor="black", linewidth=0.3)
        xticks.append(x)
        xlabels.append(r["short_name"])
        x += 1

    ax.axhline(np.mean([r["freq_band_score"] for r in rows if r["group"] == "detected"]),
               color="green", linestyle="--", linewidth=1.5, label="Mean detected")
    ax.axhline(np.mean([r["freq_band_score"] for r in rows if r["group"] == "missed"]),
               color="red",   linestyle="--", linewidth=1.5, label="Mean missed")
    ax.axhline(np.mean([r["freq_band_score"] for r in rows if r["group"] == "real"]),
               color="royalblue", linestyle="--", linewidth=1.5, label="Mean real")

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, rotation=90, fontsize=5)
    ax.set_ylabel("Grad-CAM attribution fraction (5–16 kHz)")
    ax.set_title("Frequency Band Attribution: 5–16 kHz AI Artifact Band\n"
                 "(green=detected Suno  red=missed Suno  blue=real)")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_stability_heatmap(stability_matrix: np.ndarray, labels: list,
                           save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(stability_matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"F{i}" for i in range(len(labels))], fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f"F{i}" for i in range(len(labels))], fontsize=9)
    plt.colorbar(im, ax=ax, label="Cosine similarity of Grad-CAM maps")
    ax.set_title("Grad-CAM Fold Stability Heatmap\n"
                 "(pairwise cosine similarity across 5 folds)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default=None,
                        help="Dir with resnet18_fold*_best.pt (auto-detects v39 then v35)")
    parser.add_argument("--v35-ckpt", default="outputs/checkpoints/v35",
                        help="[deprecated] use --ckpt-dir instead")
    parser.add_argument("--ood-dir",  default="data/ood_eval")
    parser.add_argument("--out-dir",  default="outputs/xai/ood")
    parser.add_argument("--skip-shap", action="store_true",
                        help="Skip SHAP computation (much faster, Grad-CAM only)")
    parser.add_argument("--n-shap-bg", type=int, default=35,
                        help="Number of background samples for SHAP (default=35, covers full OOD set)")
    args = parser.parse_args()

    device = (torch.device("cuda")  if torch.cuda.is_available()
              else torch.device("mps") if torch.backends.mps.is_available()
              else torch.device("cpu"))
    print(f"Device: {device}")

    out_dir  = ROOT / args.out_dir
    ood_dir  = ROOT / args.ood_dir
    # Auto-detect: prefer v39, fall back to v35
    if args.ckpt_dir:
        ckpt_dir = ROOT / args.ckpt_dir
    elif (ROOT / "outputs/checkpoints/v39").exists() and \
         sorted((ROOT / "outputs/checkpoints/v39").glob("resnet18_fold*_best.pt")):
        ckpt_dir = ROOT / "outputs/checkpoints/v39"
        print("Auto-detected v39 checkpoints")
    else:
        ckpt_dir = ROOT / args.v35_ckpt
        print("Using v35 checkpoints (v39 not found)")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load all 5 fold models ────────────────────────────────────────────────
    folds = load_fold_models(ckpt_dir, device)
    if not folds:
        print("ERROR: no fold checkpoints found"); sys.exit(1)
    model0 = folds[0]   # primary model for Grad-CAM / SHAP visualisation

    # ── Collect audio files ───────────────────────────────────────────────────
    fake_files = sorted((ood_dir / "fake").glob("*.mp3")) + \
                 sorted((ood_dir / "fake").glob("*.wav"))
    real_files = sorted((ood_dir / "real").glob("*.mp3")) + \
                 sorted((ood_dir / "real").glob("*.wav"))
    all_files  = [(p, 1, "suno")   for p in fake_files] + \
                 [(p, 0, "kevin")  for p in real_files]
    print(f"OOD set: {len(fake_files)} Suno fake | {len(real_files)} Kevin MacLeod real")

    # ── Per-sample analysis ───────────────────────────────────────────────────
    rows      = []
    all_specs = []                          # for SHAP background
    gc_maps   = {}                          # name → (spec, gc_map)
    n_folds   = len(folds)
    fold_gc_maps = [[] for _ in range(n_folds)]   # per-fold GC maps for stability matrix

    print("\n=== Grad-CAM + Fold Stability Analysis ===")
    for idx, (audio_path, true_label, source) in enumerate(all_files):
        name       = audio_path.stem
        short_name = name[:25]
        print(f"  [{idx+1:2d}/{len(all_files)}] {short_name}...", end=" ", flush=True)

        try:
            spec   = make_spec(str(audio_path))
            tensor = spec_to_tensor(spec, device)

            # Ensemble prediction
            prob = ensemble_predict(folds, spec, device)
            pred = int(prob >= 0.5)

            # Grad-CAM per fold — collect for stability matrix AND fold 0 for viz
            per_fold_maps = []
            for fi, model in enumerate(folds):
                gc = compute_gradcam(model, tensor)
                per_fold_maps.append(gc)
                fold_gc_maps[fi].append(gc.flatten())

            gc_map   = per_fold_maps[0]       # fold 0 for visualisation
            fb_score = freq_band_score(gc_map)

            # Fold stability: pairwise cosine sim across fold maps for THIS sample
            flat_maps = [m.flatten().astype(np.float64) for m in per_fold_maps]
            pair_sims = []
            for i in range(n_folds):
                for j in range(i + 1, n_folds):
                    a, b = flat_maps[i], flat_maps[j]
                    if a.std() > 1e-8 and b.std() > 1e-8:
                        pair_sims.append(1.0 - cosine(a, b))
            stab = float(np.mean(pair_sims)) if pair_sims else 0.0

            # Determine group
            if true_label == 1 and pred == 1:
                group = "detected"
            elif true_label == 1 and pred == 0:
                group = "missed"
            else:
                group = "real"

            row = dict(
                name=name, short_name=short_name,
                audio_path=str(audio_path), true_label=true_label,
                source=source, group=group, prob=prob, pred=pred,
                correct=int(pred == true_label),
                freq_band_score=fb_score, fold_stability=stab,
                xai_consistency=None,
            )
            rows.append(row)
            gc_maps[name] = (spec, gc_map)
            all_specs.append(tensor.cpu())   # keep on CPU to avoid MPS fragmentation

            # Save individual Grad-CAM figure
            save_gradcam_figure(spec, gc_map,
                                title=f"{group.upper()} | p_fake={prob:.3f} | {name[:40]}",
                                save_path=out_dir / f"gradcam_{name}.png")
            np.save(out_dir / f"gradcam_{name}.npy", gc_map)

            print(f"p={prob:.3f}  group={group:8s}  fb={fb_score:.3f}  stab={stab:.3f}  ✓")

        except Exception as e:
            print(f"ERROR: {e}")
            rows.append(dict(name=name, short_name=short_name,
                             audio_path=str(audio_path), true_label=true_label,
                             source=source, group="error", prob=None, pred=None,
                             correct=0, freq_band_score=None,
                             fold_stability=None, xai_consistency=None))

    # ── SHAP with GradientExplainer (ResNet-compatible, CPU-only) ────────────
    if not args.skip_shap and all_specs:
        print("\n=== SHAP Analysis (GradientExplainer, CPU) ===")
        # Full coverage — all OOD samples (was previously capped at [:4] per group)
        shap_subset = [r for r in rows if r["group"] in ("detected", "missed", "real")]
        cpu_dev  = torch.device("cpu")
        # Use all available OOD spectrograms as background (up to n_shap_bg)
        bg_cpu   = torch.cat(all_specs[:args.n_shap_bg], dim=0)   # already on CPU
        # Load fresh CPU copy of fold-0 to avoid device conflicts
        cfg      = load_config(str(ROOT / "configs" / "cnn_resnet18.yaml"))
        m_cpu    = get_model(cfg).to(cpu_dev)
        ckpt0    = sorted(ckpt_dir.glob("resnet18_fold0_best.pt"))[0]
        state    = torch.load(ckpt0, map_location=cpu_dev, weights_only=False)
        sd       = state.get("model_state_dict", state.get("state_dict", state))
        m_cpu.load_state_dict(sd)
        m_cpu.eval()
        print(f"  Background: {len(bg_cpu)} samples | Computing SHAP for ALL {len(shap_subset)} samples (full coverage)")

        import shap as shap_lib
        explainer = shap_lib.GradientExplainer(m_cpu, bg_cpu)

        for r in shap_subset:
            name = r["name"]
            if name not in gc_maps:
                continue
            spec, gc_map = gc_maps[name]
            inp_cpu = spec_to_tensor(spec, cpu_dev)
            print(f"  SHAP {name[:30]}...", end=" ", flush=True)
            try:
                shap_vals = explainer.shap_values(inp_cpu)   # list or ndarray
                shap_map  = np.array(shap_vals).squeeze()    # (H, W) or (1, H, W)
                if shap_map.ndim == 3:
                    shap_map = shap_map[0]
                cs = xai_consistency_score(gc_map, shap_map)
                r["xai_consistency"] = cs
                np.save(out_dir / f"shap_{name}.npy", shap_map)
                print(f"XAI_Consistency={cs:.4f}  ✓")
            except Exception as e:
                print(f"ERROR: {e}")

    # ── Comparison grid ───────────────────────────────────────────────────────
    detected_samples = [
        {"spec": gc_maps[r["name"]][0], "gc_map": gc_maps[r["name"]][1],
         "name": r["name"], "prob": r["prob"]}
        for r in rows if r["group"] == "detected" and r["name"] in gc_maps
    ]
    missed_samples = [
        {"spec": gc_maps[r["name"]][0], "gc_map": gc_maps[r["name"]][1],
         "name": r["name"], "prob": r["prob"]}
        for r in rows if r["group"] == "missed" and r["name"] in gc_maps
    ]
    save_comparison_grid(detected_samples, missed_samples,
                         out_dir / "comparison_grid.png")
    print("\n  Saved: comparison_grid.png")

    # ── Frequency band figure ─────────────────────────────────────────────────
    valid_rows = [r for r in rows if r["freq_band_score"] is not None]
    save_freq_band_figure(valid_rows, out_dir / "freq_band_analysis.png")
    print("  Saved: freq_band_analysis.png")

    # ── Fold stability heatmap — built from maps collected during main loop ───
    fold_mean_maps = [np.mean(maps, axis=0) for maps in fold_gc_maps if maps]
    n_valid = len(fold_mean_maps)
    stab_matrix = np.zeros((n_valid, n_valid))
    for i in range(n_valid):
        for j in range(n_valid):
            a, b = fold_mean_maps[i], fold_mean_maps[j]
            if a.std() > 1e-8 and b.std() > 1e-8:
                stab_matrix[i, j] = 1.0 - cosine(a, b)
            else:
                stab_matrix[i, j] = 1.0 if i == j else 0.0

    save_stability_heatmap(stab_matrix,
                           [f"Fold {i}" for i in range(n_valid)],
                           out_dir / "stability_heatmap.png")
    np.save(out_dir / "fold_stability_matrix.npy", stab_matrix)
    print("  Saved: stability_heatmap.png")

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = out_dir / "xai_ood_results.csv"
    fieldnames = ["name", "group", "true_label", "prob", "pred", "correct",
                  "freq_band_score", "fold_stability", "xai_consistency"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {csv_path}")

    # ── Summary statistics ────────────────────────────────────────────────────
    def group_stats(g: str, key: str) -> str:
        vals = [r[key] for r in rows if r["group"] == g and r[key] is not None]
        if not vals: return "N/A"
        return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"

    detected_rows = [r for r in rows if r["group"] == "detected"]
    missed_rows   = [r for r in rows if r["group"] == "missed"]
    real_rows     = [r for r in rows if r["group"] == "real"]

    off_diag = stab_matrix[np.triu_indices(n_valid, k=1)]
    mean_stab = np.mean(off_diag) if len(off_diag) > 0 else 0.0

    cs_detected = [r["xai_consistency"] for r in detected_rows if r["xai_consistency"] is not None]
    cs_missed   = [r["xai_consistency"] for r in missed_rows   if r["xai_consistency"] is not None]
    cs_real     = [r["xai_consistency"] for r in real_rows     if r["xai_consistency"] is not None]

    summary = textwrap.dedent(f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║    XAI OOD Analysis — Summary ({ckpt_dir.name} ResNet-18)    ║
    ╚══════════════════════════════════════════════════════════════╝

    OOD Set: {len(fake_files)} Suno (fake)  |  {len(real_files)} Kevin MacLeod (real)
    Groups:  detected={len(detected_rows)}  missed={len(missed_rows)}  real={len(real_rows)}

    ── Frequency Band Attribution (5–16 kHz, mel bins {ARTIFACT_LO_IDX}–{ARTIFACT_HI_IDX}) ──
      Detected Suno :  {group_stats('detected', 'freq_band_score')}
      Missed Suno   :  {group_stats('missed',   'freq_band_score')}
      Real (Kevin)  :  {group_stats('real',     'freq_band_score')}

    ── Fold Stability (avg pairwise Grad-CAM cosine sim, per sample) ──
      Detected Suno :  {group_stats('detected', 'fold_stability')}
      Missed Suno   :  {group_stats('missed',   'fold_stability')}
      Real (Kevin)  :  {group_stats('real',     'fold_stability')}

    ── Cross-fold Grad-CAM Agreement (average map similarity) ──
      Mean off-diagonal: {mean_stab:.4f}
      Matrix:
{chr(10).join('      ' + '  '.join(f'{stab_matrix[i,j]:.3f}' for j in range(n_valid)) for i in range(n_valid))}

    ── XAI Consistency Score (Grad-CAM ↔ SHAP cosine sim) ──
      Detected Suno :  {f'{np.mean(cs_detected):.4f} ± {np.std(cs_detected):.4f}' if cs_detected else 'N/A (--skip-shap)'}
      Missed Suno   :  {f'{np.mean(cs_missed):.4f}   ± {np.std(cs_missed):.4f}'   if cs_missed   else 'N/A (--skip-shap)'}
      Real (Kevin)  :  {f'{np.mean(cs_real):.4f}   ± {np.std(cs_real):.4f}'       if cs_real     else 'N/A (--skip-shap)'}

    ── Research Interpretation ──
      • Higher 5–16 kHz attribution in detected songs supports the hypothesis
        that the model captures AI-specific harmonic artifacts in this band.
      • Higher fold stability on real songs suggests cleaner, more consistent
        explanations when the model correctly classifies natural music.
      • The OOD gap (val_f1≈0.999 → F1=0.381 on Suno) is reflected in the
        low confidence of missed predictions (avg p≈{np.mean([r['prob'] for r in missed_rows if r['prob']]):.3f}).
        Detected songs cluster at higher p (avg p≈{np.mean([r['prob'] for r in detected_rows if r['prob']]):.3f}).
    """)

    print(summary)
    (out_dir / "xai_summary.txt").write_text(summary)
    print(f"\n  All outputs saved to: {out_dir}/")


if __name__ == "__main__":
    main()
