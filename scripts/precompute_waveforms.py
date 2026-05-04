#!/usr/bin/env python3
"""
Precompute 16kHz waveforms from stored mel spectrograms using Griffin-Lim.

Reads .npy mel spectrograms from GCS or local disk, reconstructs waveforms
at 44100 Hz via Griffin-Lim, resamples to 16 kHz, and saves as .npy arrays.

Usage (on GCP VM):
  python scripts/precompute_waveforms.py \
    --spec-dir gs://com748-deepfake-music/spectrograms_44100 \
    --metadata data/processed/metadata.csv \
    --out-dir /data/waveforms_16k \
    --n-samples 20000 \
    --n-workers 8 \
    --n-iter 8

Usage (local, for testing):
  python scripts/precompute_waveforms.py \
    --spec-dir data/processed/spectrograms \
    --metadata data/processed/metadata.csv \
    --out-dir /tmp/waveforms_16k \
    --n-samples 100 \
    --n-workers 4 \
    --n-iter 8
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd


def derive_source(fp):
    name = os.path.basename(str(fp))
    if name.startswith("fakemusic_caps"):
        return "fakemusic_caps"
    elif name.startswith("fma_"):
        return "fma"
    return "sonics"


def convert_one(args):
    """Convert a single .npy mel spectrogram → 16kHz waveform .npy."""
    filepath, out_dir, n_iter = args
    try:
        import librosa
        out_path = Path(out_dir) / Path(filepath).name
        if out_path.exists():
            return filepath, True, "already exists"

        # Load spectrogram — handle GCS paths via gsutil if needed
        if str(filepath).startswith("gs://"):
            import subprocess, tempfile
            tmp = tempfile.mktemp(suffix=".npy")
            subprocess.run(["gsutil", "-q", "cp", filepath, tmp], check=True)
            mel_norm = np.load(tmp).astype(np.float32)
            os.unlink(tmp)
        else:
            mel_norm = np.load(filepath).astype(np.float32)

        # Reconstruct waveform at 44100 Hz (matching original spectrogram params)
        mel_power = np.exp(mel_norm)
        audio_44k = librosa.feature.inverse.mel_to_audio(
            mel_power, sr=44100, n_fft=2048, hop_length=512, n_iter=n_iter
        )
        # Resample to 16 kHz (Wav2Vec2 expected input)
        audio_16k = librosa.resample(audio_44k, orig_sr=44100, target_sr=16000)

        # Pad/trim to exactly 5 seconds at 16 kHz = 80,000 samples
        target = 80000
        if len(audio_16k) < target:
            audio_16k = np.pad(audio_16k, (0, target - len(audio_16k)))
        else:
            audio_16k = audio_16k[:target]

        np.save(out_path, audio_16k.astype(np.float32))
        return filepath, True, "ok"
    except Exception as e:
        return filepath, False, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec-dir", required=True,
                        help="Directory containing .npy spectrograms (local or gs://)")
    parser.add_argument("--metadata", default="data/processed/metadata.csv")
    parser.add_argument("--out-dir", required=True,
                        help="Output directory for 16kHz .npy waveforms")
    parser.add_argument("--n-samples", type=int, default=20000,
                        help="Total samples to precompute (balanced real/fake). 0 = all.")
    parser.add_argument("--n-workers", type=int, default=cpu_count(),
                        help="Number of parallel workers")
    parser.add_argument("--n-iter", type=int, default=8,
                        help="Griffin-Lim iterations (8 = good quality/speed tradeoff)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load and filter metadata
    df = pd.read_csv(args.metadata)
    df["dataset_source"] = df["filepath"].apply(derive_source)
    df = df[df["dataset_source"] != "fakemusic_caps"].reset_index(drop=True)
    print(f"Total samples after FMC removal: {len(df)}")
    print(f"  Real: {(df.label==0).sum()} | Fake: {(df.label==1).sum()}")

    # Stratified subsample if requested
    if args.n_samples > 0 and args.n_samples < len(df):
        n_each = args.n_samples // 2
        real = df[df.label == 0].sample(n=n_each, random_state=42)
        fake = df[df.label == 1].sample(n=n_each, random_state=42)
        df = pd.concat([real, fake]).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"Stratified subset: {len(df)} samples ({n_each} real + {n_each} fake)")

    # Resolve filepaths to spec_dir
    spec_dir = args.spec_dir.rstrip("/")
    filepaths = [
        f"{spec_dir}/{Path(fp).name}" if not str(fp).startswith(spec_dir)
        else str(fp)
        for fp in df["filepath"]
    ]

    # Save subset metadata for use in training
    df["filepath_16k"] = [str(out_dir / Path(fp).name) for fp in df["filepath"]]
    meta_out = out_dir / "metadata_wav2vec2_subset.csv"
    df.to_csv(meta_out, index=False)
    print(f"Metadata saved: {meta_out}")

    # Precompute
    total = len(filepaths)
    work = [(fp, str(out_dir), args.n_iter) for fp in filepaths]

    print(f"\nPrecomputing {total} waveforms with {args.n_workers} workers, n_iter={args.n_iter}...")
    t0 = time.time()
    done = errors = 0

    with Pool(args.n_workers) as pool:
        for i, (fp, ok, msg) in enumerate(pool.imap_unordered(convert_one, work), 1):
            if ok:
                done += 1
            else:
                errors += 1
                print(f"  ERROR {Path(fp).name}: {msg}")
            if i % 500 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / elapsed
                eta = (total - i) / rate if rate > 0 else 0
                print(f"  [{i}/{total}] done={done} errors={errors} "
                      f"rate={rate:.1f}/s ETA={eta/60:.1f}min")

    elapsed = time.time() - t0
    print(f"\nDone. {done}/{total} converted in {elapsed/60:.1f} min ({errors} errors)")
    print(f"Output: {out_dir}")
    print(f"Metadata: {meta_out}")


if __name__ == "__main__":
    sys.path.insert(0, ".")
    main()
