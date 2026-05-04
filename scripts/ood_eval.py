#!/usr/bin/env python3
"""
OOD Evaluation Script — COM748 MSc DeepFake Music Detection
============================================================
Runs v34 and/or v35 ResNet-18 checkpoints over the OOD evaluation set
(data/ood_eval/fake/ and data/ood_eval/real/) and prints a comparison table.

Usage (from repo root):
    # Evaluate v34 only (before v35 is trained):
    python scripts/ood_eval.py --v34-ckpt outputs/checkpoints/v34

    # Evaluate both v34 and v35:
    python scripts/ood_eval.py --v34-ckpt outputs/checkpoints/v34 \
                               --v35-ckpt outputs/checkpoints/v35

    # Custom OOD dir:
    python scripts/ood_eval.py --v34-ckpt outputs/checkpoints/v34 \
                               --ood-dir data/ood_eval

Outputs:
    - Console table (per-file predictions + confidence)
    - outputs/ood_eval_results.csv
    - Console summary (accuracy, F1, precision, recall per version)
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import numpy as np
import torch

# ── Ensure project root on path ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.model_factory import get_model
from src.utils.config import load_config

# ── Spectrogram parameters per version ───────────────────────────────────────
# These are FIXED per training run — do not read from config (which may change).
V34_PARAMS = dict(sr=16000,  n_mels=128, n_fft=1024, hop_length=512, duration=5)
V35_PARAMS = dict(sr=44100,  n_mels=128, n_fft=2048, hop_length=512, duration=5)


def _make_spec(audio_path: str, params: dict) -> np.ndarray:
    """Load audio and compute mel spectrogram per version parameters."""
    import librosa
    sr       = params['sr']
    duration = params['duration']
    n_mels   = params['n_mels']
    n_fft    = params['n_fft']
    hop      = params['hop_length']

    target_samples  = sr * duration
    target_frames   = 1 + (duration * sr) // hop

    # Load only first (duration+1)s for speed, then trim silence
    audio, _ = librosa.load(audio_path, sr=sr, mono=True, duration=duration + 1.0)
    audio, _ = librosa.effects.trim(audio, top_db=20)

    if len(audio) >= target_samples:
        audio = audio[:target_samples]
    else:
        audio = np.pad(audio, (0, target_samples - len(audio)), mode='constant')

    mel    = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels,
                                            n_fft=n_fft, hop_length=hop)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Enforce exact frame count (librosa centre=True off-by-one guard)
    if mel_db.shape[1] < target_frames:
        mel_db = np.pad(mel_db, ((0, 0), (0, target_frames - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :target_frames]

    mean, std = mel_db.mean(), mel_db.std() + 1e-8
    return ((mel_db - mean) / std).astype(np.float32)


def _load_ensemble(ckpt_dir: Path, device: torch.device) -> torch.nn.Module:
    """Load all fold checkpoints from ckpt_dir and return an ensemble wrapper."""
    checkpoints = sorted(ckpt_dir.glob('resnet18_fold*_best.pt'))
    if not checkpoints:
        raise FileNotFoundError(
            f'No resnet18_fold*_best.pt found in {ckpt_dir}.\n'
            f'Files present: {list(ckpt_dir.iterdir())}'
        )

    cfg   = load_config(str(ROOT / 'configs' / 'cnn_resnet18.yaml'))
    folds = []
    for ckpt_path in checkpoints:
        model = get_model(cfg).to(device)
        state = torch.load(ckpt_path, map_location=device)
        # Handle checkpoint dict wrapping
        state_dict = state.get('model_state_dict', state.get('state_dict', state))
        model.load_state_dict(state_dict)
        model.eval()
        folds.append(model)

    print(f'  Loaded {len(folds)} fold checkpoint(s) from {ckpt_dir}')
    return folds


def _predict(folds: list, spec: np.ndarray, device: torch.device) -> float:
    """Ensemble predict — average sigmoid logits over folds."""
    tensor = torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0).to(device)
    logits = []
    with torch.no_grad():
        for model in folds:
            logit = model(tensor).squeeze()
            logits.append(logit.item())
    return float(torch.sigmoid(torch.tensor(sum(logits) / len(logits))).item())


def _metrics(labels: list[int], preds: list[int], probs: list[float]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    return {
        'accuracy':  accuracy_score(labels, preds),
        'f1':        f1_score(labels, preds, zero_division=0),
        'precision': precision_score(labels, preds, zero_division=0),
        'recall':    recall_score(labels, preds, zero_division=0),
        'roc_auc':   roc_auc_score(labels, probs) if len(set(labels)) > 1 else float('nan'),
    }


def main():
    parser = argparse.ArgumentParser(description='OOD evaluation for v34 / v35 / v39 models')
    parser.add_argument('--v34-ckpt', type=str, default=None,
                        help='Path to dir containing v34 resnet18_fold*_best.pt files')
    parser.add_argument('--v35-ckpt', type=str, default=None,
                        help='Path to dir containing v35 resnet18_fold*_best.pt files')
    parser.add_argument('--v39-ckpt', type=str, default=None,
                        help='Path to dir containing v39 resnet18_fold*_best.pt files (no FakeMusicCaps)')
    parser.add_argument('--ood-dir',  type=str, default='data/ood_eval',
                        help='Root dir with fake/ and real/ subdirs')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Decision threshold for fake (default 0.5)')
    parser.add_argument('--out-csv', type=str, default='outputs/ood_eval_results.csv')
    args = parser.parse_args()

    if not args.v34_ckpt and not args.v35_ckpt and not args.v39_ckpt:
        parser.error('Provide at least one of --v34-ckpt, --v35-ckpt, or --v39-ckpt')

    device = (torch.device('cuda') if torch.cuda.is_available()
              else torch.device('mps') if torch.backends.mps.is_available()
              else torch.device('cpu'))
    print(f'Device: {device}')

    ood_dir = ROOT / args.ood_dir
    fake_files = sorted((ood_dir / 'fake').glob('*.mp3')) + \
                 sorted((ood_dir / 'fake').glob('*.wav'))
    real_files = sorted((ood_dir / 'real').glob('*.mp3')) + \
                 sorted((ood_dir / 'real').glob('*.wav'))
    all_files  = [(p, 1) for p in fake_files] + [(p, 0) for p in real_files]

    if not all_files:
        print(f'No audio files found in {ood_dir}/fake/ or {ood_dir}/real/')
        sys.exit(1)

    print(f'\nOOD set: {len(fake_files)} fake  |  {len(real_files)} real')

    # ── Load models ────────────────────────────────────────────────────────────
    v34_folds = _load_ensemble(Path(args.v34_ckpt), device) if args.v34_ckpt else None
    v35_folds = _load_ensemble(Path(args.v35_ckpt), device) if args.v35_ckpt else None
    v39_folds = _load_ensemble(Path(args.v39_ckpt), device) if args.v39_ckpt else None

    # ── Run inference ──────────────────────────────────────────────────────────
    rows = []
    print(f'\n{"File":<45} {"True":>5} {"v34_p":>7} {"v34":>5}', end='')
    if v35_folds: print(f' {"v35_p":>7} {"v35":>5}', end='')
    if v39_folds: print(f' {"v39_p":>7} {"v39":>5}', end='')
    print()
    print('-' * (65 + (15 if v35_folds else 0) + (15 if v39_folds else 0)))

    for audio_path, true_label in all_files:
        row = {'file': audio_path.name, 'true_label': true_label,
               'true_class': 'fake' if true_label == 1 else 'real'}

        # v34
        if v34_folds:
            try:
                spec   = _make_spec(str(audio_path), V34_PARAMS)
                prob   = _predict(v34_folds, spec, device)
                pred   = int(prob >= args.threshold)
                row.update({'v34_prob': round(prob, 4), 'v34_pred': pred,
                             'v34_class': 'fake' if pred else 'real',
                             'v34_correct': int(pred == true_label)})
            except Exception as e:
                row.update({'v34_prob': None, 'v34_pred': None, 'v34_class': f'ERR:{e}', 'v34_correct': 0})

        # v35
        if v35_folds:
            try:
                spec   = _make_spec(str(audio_path), V35_PARAMS)
                prob   = _predict(v35_folds, spec, device)
                pred   = int(prob >= args.threshold)
                row.update({'v35_prob': round(prob, 4), 'v35_pred': pred,
                             'v35_class': 'fake' if pred else 'real',
                             'v35_correct': int(pred == true_label)})
            except Exception as e:
                row.update({'v35_prob': None, 'v35_pred': None, 'v35_class': f'ERR:{e}', 'v35_correct': 0})

        # v39 (no FakeMusicCaps — same audio params as v35)
        if v39_folds:
            try:
                spec   = _make_spec(str(audio_path), V35_PARAMS)
                prob   = _predict(v39_folds, spec, device)
                pred   = int(prob >= args.threshold)
                row.update({'v39_prob': round(prob, 4), 'v39_pred': pred,
                             'v39_class': 'fake' if pred else 'real',
                             'v39_correct': int(pred == true_label)})
            except Exception as e:
                row.update({'v39_prob': None, 'v39_pred': None, 'v39_class': f'ERR:{e}', 'v39_correct': 0})

        rows.append(row)

        # Print row
        name_trunc = audio_path.name[:44]
        true_str   = 'FAKE' if true_label else 'REAL'
        line = f'{name_trunc:<45} {true_str:>5}'
        if v34_folds:
            v34p = row.get('v34_prob')
            v34c = row.get('v34_class','?')
            mark = '✓' if row.get('v34_correct') else '✗'
            line += f' {v34p:>7.4f} {v34c[:4]:>4}{mark}'
        if v35_folds:
            v35p = row.get('v35_prob')
            v35c = row.get('v35_class','?')
            mark = '✓' if row.get('v35_correct') else '✗'
            line += f' {v35p:>7.4f} {v35c[:4]:>4}{mark}'
        if v39_folds:
            v39p = row.get('v39_prob')
            v39c = row.get('v39_class','?')
            mark = '✓' if row.get('v39_correct') else '✗'
            line += f' {v39p:>7.4f} {v39c[:4]:>4}{mark}'
        print(line)

    # ── Metrics summary ────────────────────────────────────────────────────────
    labels = [r['true_label'] for r in rows]
    print(f'\n{"="*60}')
    print('SUMMARY')
    print(f'{"="*60}')

    for version, key_p, key_pred, key_corr in [
        ('v34', 'v34_prob', 'v34_pred', 'v34_correct'),
        ('v35', 'v35_prob', 'v35_pred', 'v35_correct'),
        ('v39', 'v39_prob', 'v39_pred', 'v39_correct'),
    ]:
        if not any(key_p in r for r in rows):
            continue
        probs = [r[key_p] for r in rows if r.get(key_p) is not None]
        preds = [r[key_pred] for r in rows if r.get(key_pred) is not None]
        valid_labels = [r['true_label'] for r in rows if r.get(key_p) is not None]
        correct = sum(r.get(key_corr, 0) for r in rows)
        m = _metrics(valid_labels, preds, probs)
        print(f'\n  {version} (sr={"16000" if version=="v34" else "44100"}'
              f'{", no FakeMusicCaps" if version=="v39" else ""}):')
        print(f'    Correct: {correct}/{len(valid_labels)}  '
              f'Acc={m["accuracy"]:.3f}  F1={m["f1"]:.3f}  '
              f'Prec={m["precision"]:.3f}  Rec={m["recall"]:.3f}  '
              f'AUC={m["roc_auc"]:.3f}')
        # Break down by class
        fake_rows = [r for r in rows if r['true_label'] == 1 and r.get(key_p) is not None]
        real_rows = [r for r in rows if r['true_label'] == 0 and r.get(key_p) is not None]
        if fake_rows:
            fake_acc = sum(r.get(key_corr,0) for r in fake_rows) / len(fake_rows)
            fake_avg = sum(r.get(key_p,0) for r in fake_rows) / len(fake_rows)
            print(f'    Fake songs: {fake_acc:.0%} detected  (avg p_fake={fake_avg:.3f})')
        if real_rows:
            real_acc = sum(r.get(key_corr,0) for r in real_rows) / len(real_rows)
            real_avg = sum(r.get(key_p,0) for r in real_rows) / len(real_rows)
            print(f'    Real songs: {real_acc:.0%} correct  (avg p_fake={real_avg:.3f})')

    # ── Save CSV ───────────────────────────────────────────────────────────────
    import csv
    out_path = ROOT / args.out_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
        with open(out_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f'\n  Results saved → {out_path}')


if __name__ == '__main__':
    main()
