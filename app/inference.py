from __future__ import annotations
"""
Single-sample inference pipeline for the Gradio UI.
Lazy-loads models on first request and caches them in memory.
Supports ResNet-18 (mel spectrogram) and Wav2Vec2 (raw 16kHz waveform).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

import numpy as np
import torch
import librosa

from src.models.model_factory import get_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.xai.gradcam import compute_gradcam
from src.xai.visualizer import overlay_heatmap


def _make_spec(audio_path: str, sr: int, n_mels: int, n_fft: int,
               hop_length: int, duration: int) -> np.ndarray:
    """
    Log-mel spectrogram matching the preprocessing used during ResNet-18 training.
    Consistent with gcp_preprocess.py and ood_eval.py.
    """
    target_samples = sr * duration
    target_frames  = 1 + (target_samples // hop_length)

    audio, _ = librosa.load(audio_path, sr=sr, mono=True, duration=duration + 1.0)
    audio, _ = librosa.effects.trim(audio, top_db=20)

    if len(audio) >= target_samples:
        audio = audio[:target_samples]
    else:
        audio = np.pad(audio, (0, target_samples - len(audio)), mode="constant")

    mel    = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels,
                                            n_fft=n_fft, hop_length=hop_length)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < target_frames:
        mel_db = np.pad(mel_db, ((0, 0), (0, target_frames - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :target_frames]

    mean, std = mel_db.mean(), mel_db.std() + 1e-8
    return ((mel_db - mean) / std).astype(np.float32)


def _make_waveform(audio_path: str, sr: int = 16000, duration: int = 5) -> np.ndarray:
    """
    Raw waveform at 16kHz matching the preprocessing used during Wav2Vec2 training.
    Returns float32 array of shape (T,) where T = sr * duration = 80000.
    """
    target_samples = sr * duration

    audio, _ = librosa.load(audio_path, sr=sr, mono=True, duration=duration + 1.0)
    audio, _ = librosa.effects.trim(audio, top_db=20)

    if len(audio) >= target_samples:
        audio = audio[:target_samples]
    else:
        audio = np.pad(audio, (0, target_samples - len(audio)), mode="constant")

    # Normalise to [-1, 1] — matches Wav2Vec2 expected input range
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio / max_val
    return audio.astype(np.float32)


_model_cache: dict = {}

if torch.cuda.is_available():
    _device = torch.device("cuda")
elif torch.backends.mps.is_available():
    _device = torch.device("mps")
else:
    _device = torch.device("cpu")


def _resolve_checkpoint_pattern(patterns: list[str]) -> str:
    """Return first pattern that matches at least one file."""
    for p in patterns:
        if sorted(Path(".").glob(p)):
            return p
    return patterns[-1]


MODEL_CONFIGS = {
    "CNN (ResNet-18)": {
        "config": "configs/cnn_resnet18.yaml",
        "checkpoint_pattern": _resolve_checkpoint_pattern([
            "outputs/checkpoints/v39/resnet18_fold*_best.pt",
            "outputs/checkpoints/v35/resnet18_fold*_best.pt",
        ]),
    },
    "Transformer (Wav2Vec2)": {
        "config": "configs/transformer_wav2vec2.yaml",
        "checkpoint_pattern": "outputs/checkpoints/v12/wav2vec2_fold*_best.pt",
    },
}


def _load_model(model_key: str):
    """Load all fold checkpoints and return as an ensemble list."""
    if model_key in _model_cache:
        return _model_cache[model_key]

    info = MODEL_CONFIGS[model_key]
    cfg = load_config(info["config"])

    checkpoints = sorted(Path(".").glob(info["checkpoint_pattern"]))
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint found for {model_key}.\n"
            f"Looked for: {info['checkpoint_pattern']}"
        )

    models = []
    for ckpt in checkpoints:
        m = get_model(cfg)
        load_checkpoint(ckpt, m, _device)
        m.to(_device).eval()
        models.append(m)

    _model_cache[model_key] = (models, cfg)
    return models, cfg


def predict(
    audio_path: str,
    model_key: str = "CNN (ResNet-18)",
) -> dict:
    """
    Run inference on a single audio file using ensemble of all fold checkpoints.
    Averages logits across folds before applying sigmoid.

    ResNet-18: uses log-mel spectrogram + Grad-CAM heatmap.
    Wav2Vec2:  uses raw 16kHz waveform; no Grad-CAM (transformer attention not visualised).
    """
    models, cfg = _load_model(model_key)
    is_resnet = "resnet" in cfg.model.name.lower()

    if is_resnet:
        spec = _make_spec(
            audio_path,
            sr=cfg.data.sample_rate,
            n_mels=cfg.data.n_mels,
            n_fft=cfg.data.n_fft,
            hop_length=cfg.data.hop_length,
            duration=cfg.data.duration_seconds,
        )
        # ResNet-18 expects (B, 1, n_mels, T)
        tensor = torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0).to(_device)
    else:
        waveform = _make_waveform(
            audio_path,
            sr=cfg.data.sample_rate,
            duration=cfg.data.duration_seconds,
        )
        # Wav2Vec2 expects (B, T)
        tensor = torch.from_numpy(waveform).float().unsqueeze(0).to(_device)

    # Average logits across all fold models then apply sigmoid once
    with torch.no_grad():
        logits = torch.stack([m(tensor).squeeze(-1) for m in models])
        mean_logit = logits.mean(dim=0)
        prob_fake = float(torch.sigmoid(mean_logit).item())

    result = {
        "prob_fake": prob_fake,
        "prob_real": 1.0 - prob_fake,
        "label": "AI-Generated (Fake)" if prob_fake > 0.5 else "Real",
        "confidence": max(prob_fake, 1.0 - prob_fake),
        "gradcam_image": None,
        "xai_consistency": None,
    }

    # Grad-CAM only for ResNet-18 — CNN architecture supports layer-wise attribution
    if is_resnet:
        gc_map = compute_gradcam(models[0], tensor)
        result["gradcam_image"] = overlay_heatmap(
            spec, gc_map, title="Grad-CAM — Suspicious Regions"
        )
        result["gradcam_map"] = gc_map

    return result
