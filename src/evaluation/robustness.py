"""
Evaluate model robustness under audio post-processing conditions.
Reports F1 and XAI explanation stability per augmentation condition.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from omegaconf import DictConfig

from src.data.augmentation import ROBUSTNESS_CONDITIONS
from src.data.preprocessing import preprocess_file
from src.evaluation.metrics import compute_metrics
from src.evaluation.xai_quality import explanation_stability
from src.xai.gradcam import compute_gradcam
from src.utils.logger import get_logger

log = get_logger(__name__)


def evaluate_robustness(
    model: nn.Module,
    test_df: pd.DataFrame,
    cfg: DictConfig,
    device: torch.device,
    run_xai: bool = True,
) -> pd.DataFrame:
    """Returns a DataFrame with per-condition metrics."""
    model.eval()
    sr = cfg.data.sample_rate
    results = []

    for condition in ROBUSTNESS_CONDITIONS:
        name = condition["name"]
        aug_fn = condition["fn"]
        log.info(f"Evaluating condition: {name}")

        all_labels, all_preds, all_probs = [], [], []
        stabilities = []

        for _, row in test_df.iterrows():
            import librosa
            audio, _ = librosa.load(row["filepath"], sr=sr, mono=True)

            # Baseline spectrogram
            spec_base = preprocess_file(row["filepath"], cfg)

            # Augmented spectrogram
            if aug_fn is not None:
                audio_aug = aug_fn(audio, sr)
                import tempfile, soundfile as sf
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    sf.write(tmp.name, audio_aug, sr)
                    spec_aug = preprocess_file(tmp.name, cfg)
                    Path(tmp.name).unlink(missing_ok=True)
            else:
                spec_aug = spec_base

            tensor = torch.from_numpy(spec_aug).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                logit = model(tensor).squeeze()
                prob = torch.sigmoid(logit).item()
            pred = int(prob > 0.5)

            all_labels.append(int(row["label"]))
            all_preds.append(pred)
            all_probs.append(prob)

            if run_xai and aug_fn is not None:
                gc_base = compute_gradcam(model, torch.from_numpy(spec_base).float().unsqueeze(0).unsqueeze(0).to(device))
                gc_aug = compute_gradcam(model, tensor)
                stabilities.append(explanation_stability(gc_base, gc_aug))

        metrics = compute_metrics(all_labels, all_preds, all_probs)
        row_result = {"condition": name, **metrics}
        if stabilities:
            row_result["xai_stability"] = float(np.mean(stabilities))
        results.append(row_result)

    return pd.DataFrame(results)
