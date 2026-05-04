#!/usr/bin/env python3
"""
Create Kaggle Dataset from GCS — COM748 MSc DeepFake Music Detection
=====================================================================
Downloads the preprocessed spectrograms from GCS and creates/updates
the Kaggle dataset `sundarsrst/com748-deepfake-spectrograms-44100`.

Run this ON THE GCP VM after Phase 3 completes (data is already local):
    python3 /tmp/create_kaggle_dataset.py

Or run locally (will download from GCS first — ~20GB):
    python scripts/create_kaggle_dataset.py --from-gcs

The script:
  1. Verifies data integrity (file count, shape sample)
  2. Writes dataset-metadata.json
  3. Calls `kaggle datasets create` (first time) or `kaggle datasets version` (update)

Prerequisites:
  - kaggle CLI installed and ~/.kaggle/kaggle.json configured
  - gcloud authenticated (if --from-gcs)
  - ~25GB free disk space
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE_OWNER   = 'sundarsrst'
DATASET_SLUG   = 'com748-deepfake-spectrograms-44100'
DATASET_TITLE  = 'COM748 DeepFake Music Spectrograms (sr=44100, CD quality)'
GCS_PATH       = 'gs://com748-deepfake-music/spectrograms_44100'
EXPECTED_SHAPE = (128, 431)


def verify_data(data_dir: Path) -> bool:
    """Sanity-check the dataset before uploading."""
    spec_dir   = data_dir / 'spectrograms'
    meta_path  = data_dir / 'metadata.csv'
    splits_dir = data_dir / 'splits'

    print('\n── Verifying data integrity ──────────────────────────────')

    # Check spectrograms dir
    if not spec_dir.exists():
        print(f'  ✗ spectrograms/ not found at {spec_dir}'); return False
    npy_files = list(spec_dir.glob('*.npy'))
    print(f'  .npy files: {len(npy_files):,}')
    if len(npy_files) < 50000:
        print(f'  ✗ Expected >50k .npy files, got {len(npy_files):,}'); return False

    # Shape check on 20 random files
    sample = random.sample(npy_files, min(20, len(npy_files)))
    bad    = [f for f in sample if np.load(f).shape != EXPECTED_SHAPE]
    if bad:
        print(f'  ✗ Shape mismatch in {len(bad)} files: {np.load(bad[0]).shape} ≠ {EXPECTED_SHAPE}')
        return False
    print(f'  Shape check (20 random): ALL {EXPECTED_SHAPE} ✓')

    # Check metadata.csv
    if not meta_path.exists():
        print(f'  ✗ metadata.csv missing'); return False
    df = pd.read_csv(meta_path)
    real = (df.label == 0).sum()
    fake = (df.label == 1).sum()
    print(f'  metadata.csv: {len(df):,} rows  |  real={real:,}  fake={fake:,}')
    if len(df) < 50000:
        print(f'  ✗ metadata too small ({len(df):,} rows)'); return False

    # Check splits
    required_splits = ['fold_0_train.csv', 'fold_0_val.csv', 'test.csv']
    for s in required_splits:
        if not (splits_dir / s).exists():
            print(f'  ✗ Missing split: {s}'); return False
    print(f'  Splits: {len(list(splits_dir.glob("*.csv")))} CSV files ✓')

    print('  ✓ All checks passed')
    return True


def write_dataset_metadata(data_dir: Path) -> None:
    """Write Kaggle dataset-metadata.json."""
    meta = {
        'title':    DATASET_TITLE,
        'id':       f'{KAGGLE_OWNER}/{DATASET_SLUG}',
        'licenses': [{'name': 'CC0-1.0'}],
        'keywords': ['music', 'deepfake', 'audio', 'machine-learning', 'spectrograms'],
        'collaborators': [],
        'data': [
            {
                'description': (
                    'Mel spectrograms (128×431, sr=44100, n_fft=2048, hop=512, 5s clips) '
                    'preprocessed from SONICS, FMA Small, FakeMusicCaps. '
                    'Includes metadata.csv (filepath, label, source_dataset, algorithm) '
                    'and 5-fold stratified CV splits + held-out test.csv.'
                ),
                'name': 'spectrograms_44100',
                'path': str(data_dir),
                'schema': {
                    'fields': [
                        {'name': 'filepath',       'description': 'Relative path to .npy file'},
                        {'name': 'label',          'description': '0=real, 1=fake'},
                        {'name': 'source_dataset', 'description': 'sonics|fma|fakemusic'},
                        {'name': 'algorithm',      'description': 'AI generator name or "real"'},
                    ]
                }
            }
        ]
    }
    out_path = data_dir / 'dataset-metadata.json'
    out_path.write_text(json.dumps(meta, indent=2))
    print(f'  Wrote {out_path}')


def dataset_exists() -> bool:
    """Check if the Kaggle dataset already exists."""
    r = subprocess.run(
        ['kaggle', 'datasets', 'metadata', f'{KAGGLE_OWNER}/{DATASET_SLUG}'],
        capture_output=True, text=True
    )
    return r.returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir',  default='/data/spectrograms_44100',
                        help='Local path to preprocessed data (default: GCP VM path)')
    parser.add_argument('--from-gcs',  action='store_true',
                        help='Download from GCS first (use when running locally)')
    parser.add_argument('--dry-run',   action='store_true',
                        help='Verify and write metadata but do not upload')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    # ── Optionally download from GCS ─────────────────────────────────────────
    if args.from_gcs:
        print(f'Downloading from {GCS_PATH} → {data_dir} ...')
        data_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ['gsutil', '-m', 'rsync', '-r', GCS_PATH, str(data_dir)],
            check=True
        )
        print('Download complete.')

    if not data_dir.exists():
        print(f'Data dir not found: {data_dir}')
        print('Run on the GCP VM, or use --from-gcs to download first.')
        sys.exit(1)

    # ── Verify ────────────────────────────────────────────────────────────────
    if not verify_data(data_dir):
        print('\n✗ Verification failed. Fix issues before uploading.')
        sys.exit(1)

    # ── Write Kaggle metadata ─────────────────────────────────────────────────
    print('\n── Writing dataset metadata ──────────────────────────────')
    write_dataset_metadata(data_dir)

    if args.dry_run:
        print('\nDry run — skipping upload.')
        return

    # ── Upload to Kaggle ──────────────────────────────────────────────────────
    print('\n── Uploading to Kaggle ───────────────────────────────────')
    if dataset_exists():
        print(f'  Dataset {KAGGLE_OWNER}/{DATASET_SLUG} exists — creating new version...')
        r = subprocess.run(
            ['kaggle', 'datasets', 'version',
             '-p', str(data_dir),
             '-m', 'v35: sr=44100, n_fft=2048, shape (128,431), full SONICS+FMA+FakeMusicCaps'],
            check=True
        )
    else:
        print(f'  Creating new dataset {KAGGLE_OWNER}/{DATASET_SLUG} ...')
        r = subprocess.run(
            ['kaggle', 'datasets', 'create', '-p', str(data_dir)],
            check=True
        )

    print(f'\n✓ Done. Dataset: https://www.kaggle.com/datasets/{KAGGLE_OWNER}/{DATASET_SLUG}')


if __name__ == '__main__':
    main()
