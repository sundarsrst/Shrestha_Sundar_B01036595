#!/usr/bin/env python3
"""
GCP Parallel Audio Preprocessing — COM748 MSc Project
======================================================
Downloads SONICS, FMA Small, FakeMusicCaps raw audio and preprocesses
all files to mel spectrograms at sr=44100 using multiprocessing.Pool.

Output structure (matches what train.py / SpectrogramDataset expects):
    {out_dir}/
        spectrograms/           # FLAT — all .npy files here, no subdirs
            sonics_xxx.npy
            fma_xxx.npy
            fakemusic_xxx.npy
        metadata.csv            # filepath,label,source_dataset,algorithm
        splits/
            fold_0_train.csv ... fold_4_val.csv
            test.csv

The filepath column in metadata.csv is relative to out_dir:
    spectrograms/sonics_xxx.npy

This matches how train.py resolves files:
    spec_dir = data_root / "processed" / "spectrograms"
    spec_path = spec_dir / Path(row["filepath"]).name   # uses .name only

Expected runtime: ~2h on n2-standard-8 (8 workers) for 132k files.
Checkpoints every 1000 files — safe to interrupt and resume.

Usage (on GCP VM):
    python3 gcp_preprocess.py \\
        --out-dir /data/spectrograms_44100 \\
        --raw-dir /data/raw_audio \\
        --workers 8 \\
        --bucket com748-deepfake-music
"""
from __future__ import annotations

import argparse
import json
import os
import requests
import shutil
import subprocess
import sys
import zipfile
from multiprocessing import Pool, cpu_count
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm import tqdm

# ── Spectrogram parameters — must match configs/base.yaml ──────────────────
SAMPLE_RATE   = 44100   # CD quality; Nyquist=22050Hz captures full 5-16kHz AI artifact band
N_MELS        = 128
N_FFT         = 2048    # ~21.5Hz frequency resolution at 44100Hz
HOP_LENGTH    = 512     # 11.6ms time resolution
DURATION_S    = 5
LOAD_DURATION = DURATION_S + 1.0          # load 6s, trim silence, pad/cut to 5s
TARGET_FRAMES = 1 + (DURATION_S * SAMPLE_RATE) // HOP_LENGTH   # = 1 + 430 = 431

# ── Waveform parameters for Wav2Vec2 ────────────────────────────────────────
WAVEFORM_SR      = 16000                     # Wav2Vec2 expects 16kHz
WAVEFORM_SAMPLES = WAVEFORM_SR * DURATION_S  # 80000 samples


# ── Worker (top-level for multiprocessing pickling) ─────────────────────────

def _worker(args: tuple) -> dict:
    """Preprocess one audio file. Returns a result dict."""
    audio_path, label_int, dataset_name, out_stem, algorithm, spec_dir = args
    out_name  = f'{dataset_name}_{out_stem}.npy'
    out_path  = Path(spec_dir) / out_name          # FLAT — no real/fake subdirs

    result = {
        'status':         'ok',
        'filepath':       f'spectrograms/{out_name}',   # relative to dataset root
        'label':          label_int,
        'source_dataset': dataset_name,
        'algorithm':      algorithm,
        'stem':           out_stem,
    }

    if out_path.exists():
        result['status'] = 'skip'
        return result

    if not Path(audio_path).exists():
        result['status'] = 'error'
        result['error']  = 'file_not_found'
        return result

    try:
        # Load only first LOAD_DURATION seconds — avoids decoding entire 3-4min song
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, duration=LOAD_DURATION)
        audio, _ = librosa.effects.trim(audio, top_db=20)

        target_samples = DURATION_S * SAMPLE_RATE
        if len(audio) >= target_samples:
            audio = audio[:target_samples]
        else:
            audio = np.pad(audio, (0, target_samples - len(audio)), mode='constant')

        mel    = librosa.feature.melspectrogram(
            y=audio, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # Enforce exact frame count (guards librosa center=True off-by-one)
        if mel_db.shape[1] < TARGET_FRAMES:
            mel_db = np.pad(mel_db, ((0, 0), (0, TARGET_FRAMES - mel_db.shape[1])))
        else:
            mel_db = mel_db[:, :TARGET_FRAMES]

        mean, std = mel_db.mean(), mel_db.std() + 1e-8
        spec = ((mel_db - mean) / std).astype(np.float32)
        assert spec.shape == (N_MELS, TARGET_FRAMES), f'shape {spec.shape}'
        np.save(out_path, spec)

    except Exception as e:
        result['status'] = 'error'
        result['error']  = str(e)

    return result


# ── Waveform worker (top-level for multiprocessing pickling) ────────────────

def _worker_waveform(args: tuple) -> dict:
    """Resample one audio file to 16kHz and save as float32 .npy for Wav2Vec2."""
    audio_path, label_int, dataset_name, out_stem, algorithm, wave_dir = args
    out_name = f'{dataset_name}_{out_stem}.npy'
    out_path = Path(wave_dir) / out_name

    result = {
        'status':         'ok',
        'stem':           out_stem,
        'dataset':        dataset_name,
    }

    if out_path.exists():
        result['status'] = 'skip'
        return result

    if not Path(audio_path).exists():
        result['status'] = 'error'
        result['error']  = 'file_not_found'
        return result

    try:
        audio, _ = librosa.load(audio_path, sr=WAVEFORM_SR, mono=True, duration=LOAD_DURATION)
        audio, _ = librosa.effects.trim(audio, top_db=20)

        if len(audio) >= WAVEFORM_SAMPLES:
            audio = audio[:WAVEFORM_SAMPLES]
        else:
            audio = np.pad(audio, (0, WAVEFORM_SAMPLES - len(audio)), mode='constant')

        assert audio.shape == (WAVEFORM_SAMPLES,), f'shape {audio.shape}'
        np.save(out_path, audio.astype(np.float32))
    except Exception as e:
        result['status'] = 'error'
        result['error']  = str(e)

    return result


# ── Download helpers ─────────────────────────────────────────────────────────

def download_file(url: str, dest: Path, desc: str = '') -> None:
    if dest.exists():
        print(f'  Already exists: {dest.name}  ({dest.stat().st_size / 1e9:.2f} GB)')
        return
    print(f'  Downloading {desc} ...')
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, stream=True, timeout=300)
    r.raise_for_status()
    total = int(r.headers.get('content-length', 0))
    with open(dest, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True, desc=desc) as bar:
        for chunk in r.iter_content(65536):
            f.write(chunk)
            bar.update(len(chunk))


def extract_zip(zip_path: Path, extract_to: Path, marker_file: str = '') -> None:
    """Extract zip_path into extract_to. Skips if marker_file already exists."""
    check = extract_to / marker_file if marker_file else extract_to
    if check.exists() and (not check.is_dir() or any(check.iterdir())):
        print(f'  Already extracted to {extract_to}')
        return
    print(f'  Extracting {zip_path.name} → {extract_to} ...')
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_to)
    print('  Done.')


# ── Dataset preparers ─────────────────────────────────────────────────────────

def prepare_sonics(raw_dir: Path) -> list[tuple]:
    """Download SONICS via Kaggle CLI and build (path, label, dataset, stem, algo) pairs."""
    sonics_dir = raw_dir / 'sonics'
    mp3s = list(sonics_dir.rglob('*.mp3')) if sonics_dir.exists() else []

    if not mp3s:
        print('\n[SONICS] Downloading from Kaggle (~30 GB)...')
        sonics_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ['kaggle', 'datasets', 'download', 'awsaf49/sonics-dataset',
             '-p', str(sonics_dir), '--unzip'],
            check=True
        )
    else:
        print(f'\n[SONICS] Already present — {len(mp3s):,} MP3 files')

    # Locate dataset root by finding fake_songs.csv
    csv_hits = list(sonics_dir.rglob('fake_songs.csv'))
    assert csv_hits, f'fake_songs.csv not found under {sonics_dir}'
    dataset_root = csv_hits[0].parent
    print(f'  Dataset root: {dataset_root}')

    pairs = []

    # Fake songs
    fake_csv = dataset_root / 'fake_songs.csv'
    if fake_csv.exists():
        df = pd.read_csv(fake_csv, low_memory=False)
        for _, row in df.iterrows():
            fname = str(row['filename'])
            if not fname.endswith('.mp3'):
                fname += '.mp3'
            path = dataset_root / 'fake_songs' / fname
            pairs.append((str(path), 1, 'sonics', Path(fname).stem, str(row.get('algorithm', ''))))
        print(f'  SONICS fake: {len(df):,}')

    # Real songs — Kaggle dataset ships real_songs.csv (YouTube IDs) but NOT the audio.
    # Download via yt-dlp using 4 parallel workers.
    # Cap at 40,000 — GCP VM has ~142GB free; real songs avg ~3.5MB each = ~140GB max.
    # Combined with FMA Medium (~25k), this gives ~65k real vs ~76k fake (~46/54 ratio).
    MAX_REAL_SONGS = 40000
    real_csv = dataset_root / 'real_songs.csv'
    real_songs_dir = dataset_root / 'real_songs'
    if real_csv.exists():
        df_real = pd.read_csv(real_csv, low_memory=False)
        if 'youtube_id' in df_real.columns:
            real_songs_dir.mkdir(parents=True, exist_ok=True)
            # Install yt-dlp if needed
            try:
                subprocess.run(['yt-dlp', '--version'], check=True, capture_output=True)
            except (FileNotFoundError, subprocess.CalledProcessError):
                print('  Installing yt-dlp...')
                subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'yt-dlp'], check=True)

            # Download only up to MAX_REAL_SONGS, skip already-downloaded files
            existing = {f.stem for f in real_songs_dir.glob('*.mp3')}
            to_download = [
                row for _, row in df_real.iterrows()
                if str(row['youtube_id']) not in existing
            ][:max(0, MAX_REAL_SONGS - len(existing))]

            print(f'  SONICS real: {len(existing):,} already downloaded, {len(to_download):,} to fetch')

            # Parallel yt-dlp with 4 workers — ~4x faster than serial
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _dl_one(row):
                yt_id    = str(row['youtube_id'])
                out_tmpl = str(real_songs_dir / f'{yt_id}.%(ext)s')
                r = subprocess.run(
                    ['yt-dlp', '--no-playlist', '-x', '--audio-format', 'mp3',
                     '--audio-quality', '5',
                     '--match-filter', 'duration < 600',
                     '-o', out_tmpl, '--quiet',
                     f'https://www.youtube.com/watch?v={yt_id}'],
                    capture_output=True, timeout=120
                )
                return r.returncode == 0

            failed = 0
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = {pool.submit(_dl_one, row): row for row in to_download}
                for fut in tqdm(as_completed(futures), total=len(futures),
                                desc='SONICS real (yt-dlp ×4)', unit='song'):
                    if not fut.result():
                        failed += 1

            downloaded = list(real_songs_dir.glob('*.mp3'))
            print(f'  SONICS real downloaded: {len(downloaded):,} (failed: {failed})')

        # Build pairs from whatever is on disk (downloaded + any pre-existing)
        for mp3 in real_songs_dir.glob('*.mp3'):
            pairs.append((str(mp3), 0, 'sonics', mp3.stem, 'real'))
        print(f'  SONICS real pairs: {len([p for p in pairs if p[1]==0]):,}')

    print(f'  Total SONICS pairs: {len(pairs):,}')
    return pairs


def prepare_fma(raw_dir: Path) -> list[tuple]:
    """Download FMA Medium from freemusicarchive.org.

    FMA Medium: 25,000 tracks (~22 GB). Includes all of FMA Small (8,000 tracks)
    plus 17,000 additional. Already-processed FMA Small .npy files are skipped
    by the resume logic in run_dataset. Net new: ~17k real tracks.
    """
    fma_dir  = raw_dir / 'fma'
    zip_path = fma_dir / 'fma_medium.zip'
    # FMA zip contains a top-level fma_medium/ dir — extract to fma_dir
    extract_to  = fma_dir
    extract_dir = fma_dir / 'fma_medium'

    fma_dir.mkdir(parents=True, exist_ok=True)
    download_file(
        'https://os.unil.cloud.switch.ch/fma/fma_medium.zip',
        zip_path, 'FMA Medium (~22 GB, 25k real tracks)'
    )
    extract_zip(zip_path, extract_to, marker_file='fma_medium')

    mp3_files = [f for f in extract_dir.rglob('*.mp3') if not f.name.startswith('._')]
    print(f'\n[FMA Medium] {len(mp3_files):,} MP3 files')
    return [(str(f), 0, 'fma', f.stem, 'fma') for f in mp3_files]


def prepare_fakemusic(raw_dir: Path) -> list[tuple]:
    """Download FakeMusicCaps from Zenodo.

    The zip (~13 GB) extracts subdirectories (MusicGen_medium/, audioldm2/,
    musicldm/, mustango/, stable_audio_open/) directly into fmc_dir — NOT into
    an 'extracted/' subfolder. We use one of those subdir names as the marker.
    """
    fmc_dir  = raw_dir / 'fakemusic'
    zip_path = fmc_dir / 'FakeMusicCaps.zip'
    # Zip extracts these subdirs directly into fmc_dir
    extract_dir = fmc_dir   # scan from here for all WAV/MP3s

    fmc_dir.mkdir(parents=True, exist_ok=True)
    download_file(
        'https://zenodo.org/records/15063698/files/FakeMusicCaps.zip',
        zip_path, 'FakeMusicCaps (~13 GB, Zenodo)'
    )
    # Use 'MusicGen_medium' subdir as extraction marker (present once extracted)
    extract_zip(zip_path, fmc_dir, marker_file='MusicGen_medium')

    audio_files = [
        f for f in list(extract_dir.rglob('*.wav')) + list(extract_dir.rglob('*.mp3'))
        if not f.name.startswith('._') and '__MACOSX' not in str(f)
    ]
    print(f'\n[FakeMusicCaps] {len(audio_files):,} audio files')

    def infer_algo(p: Path) -> str:
        s = (p.stem + str(p.parent)).lower().replace('_', '')
        for algo in ['musicgen', 'musicldm', 'audioldm2', 'stableaudio', 'mustango']:
            if algo in s:
                return algo
        return 'fakemusic_caps'

    # IMPORTANT: all 5 subdirs share identical filenames (YouTube IDs).
    # Prefix with parent dir name to make stems unique across subdirs.
    # e.g. MusicGen_medium/abc123.wav → stem = "MusicGen_medium_abc123"
    return [(str(f), 1, 'fakemusic', f'{f.parent.name}_{f.stem}', infer_algo(f)) for f in audio_files]


def prepare_singfake(raw_dir: Path) -> list[tuple]:
    """Download SingFake from HuggingFace (BillGPT/singfake).

    ~13k real singing samples + ~13k fake singing samples.
    Saves each sample as a WAV file and an index CSV for resume support.
    """
    singfake_dir = raw_dir / 'singfake'
    singfake_dir.mkdir(parents=True, exist_ok=True)
    index_csv = singfake_dir / 'index.csv'

    if index_csv.exists():
        df = pd.read_csv(index_csv)
        print(f'\n[SingFake] Already downloaded — {len(df):,} files')
        pairs = []
        for _, row in df.iterrows():
            wav_path = singfake_dir / f"{row['stem']}.wav"
            if wav_path.exists():
                pairs.append((str(wav_path), int(row['label']), 'singfake',
                               row['stem'], row['algorithm']))
        print(f'  On-disk: {len(pairs):,}  (index: {len(df):,})')
        return pairs

    # Install HuggingFace datasets if needed
    try:
        from datasets import load_dataset
        import soundfile as sf
    except ImportError:
        print('  Installing huggingface datasets + soundfile...')
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-q', 'datasets', 'soundfile'],
            check=True
        )
        from datasets import load_dataset
        import soundfile as sf

    print('\n[SingFake] Downloading from HuggingFace (BillGPT/singfake)...')
    ds = load_dataset('BillGPT/singfake', trust_remote_code=True)

    records = []
    for split_name in ds.keys():
        split = ds[split_name]
        for i, item in enumerate(tqdm(split, desc=f'SingFake {split_name}', unit='file')):
            label = int(item.get('label', 0))

            # Build a stable unique stem
            if 'id' in item and item['id']:
                stem = f"sf_{split_name}_{item['id']}"
            elif 'song_id' in item and item['song_id']:
                singer = item.get('singer_id', 'unk')
                stem   = f"sf_{split_name}_{singer}_{item['song_id']}_{i:05d}"
            else:
                stem = f"sf_{split_name}_{i:05d}"

            wav_path = singfake_dir / f'{stem}.wav'
            if not wav_path.exists():
                audio = item['audio']
                sf.write(str(wav_path), audio['array'], audio['sampling_rate'])

            algo = 'singfake_fake' if label == 1 else 'real'
            records.append({'stem': stem, 'label': label, 'algorithm': algo})

    df = pd.DataFrame(records)
    df.to_csv(index_csv, index=False)
    print(f'  [SingFake] Saved {len(df):,} files '
          f'(real: {(df.label==0).sum():,} | fake: {(df.label==1).sum():,})')

    pairs = []
    for _, row in df.iterrows():
        wav_path = singfake_dir / f"{row['stem']}.wav"
        pairs.append((str(wav_path), int(row['label']), 'singfake',
                       row['stem'], row['algorithm']))
    return pairs


# ── Parallel processing ───────────────────────────────────────────────────────

def run_dataset(
    pairs: list[tuple],
    dataset_name: str,
    spec_dir: Path,
    checkpoint_dir: Path,
    workers: int,
) -> list[dict]:
    """Process all files for one dataset. Returns record list for metadata.csv."""
    ckpt_path  = checkpoint_dir / f'{dataset_name}.json'
    done_stems: set[str] = set()
    if ckpt_path.exists():
        data       = json.loads(ckpt_path.read_text())
        done_stems = set(data.get('done', []))
        print(f'  [resume] {len(done_stems):,} already done')

    records: list[dict] = []
    errors:  list[dict] = []
    n_new = 0

    # Build full arg list — include already-done files to rebuild records on resume
    todo     = []
    for p, l, d, s, a in pairs:
        if s in done_stems or (spec_dir / f'{d}_{s}.npy').exists():
            # Already done — reconstruct record without processing
            records.append({
                'filepath':       f'spectrograms/{d}_{s}.npy',
                'label':          l,
                'source_dataset': d,
                'algorithm':      a,
            })
        else:
            todo.append((p, l, d, s, a, str(spec_dir)))

    print(f'  Already done: {len(records):,} | To process: {len(todo):,} | Workers: {workers}')

    if todo:
        with Pool(processes=workers) as pool:
            for result in tqdm(
                pool.imap_unordered(_worker, todo, chunksize=16),
                total=len(todo), desc=dataset_name, unit='file'
            ):
                if result['status'] == 'error':
                    errors.append({'stem': result['stem'], 'error': result.get('error', '')})
                else:
                    records.append({
                        'filepath':       result['filepath'],
                        'label':          result['label'],
                        'source_dataset': result['source_dataset'],
                        'algorithm':      result['algorithm'],
                    })
                    done_stems.add(result['stem'])
                    if result['status'] == 'ok':
                        n_new += 1

                if n_new > 0 and n_new % 1000 == 0:
                    ckpt_path.write_text(json.dumps({'done': list(done_stems), 'errors': errors}))

    ckpt_path.write_text(json.dumps({'done': list(done_stems), 'errors': errors}))
    print(f'  [{dataset_name}] new={n_new:,} | errors={len(errors):,}')
    if errors[:3]:
        print(f'  Sample errors: {errors[:3]}')
    return records


# ── Splits builder (inlined from src/data/splitter.py) ───────────────────────

def build_splits(metadata_csv: Path, splits_dir: Path, k_folds: int = 5, seed: int = 42) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metadata_csv)
    print(f'\nBuilding {k_folds}-fold splits on {len(df):,} samples...')

    train_val_df, test_df = train_test_split(
        df, test_size=0.10, stratify=df['label'], random_state=seed
    )
    test_df.to_csv(splits_dir / 'test.csv', index=False)
    print(f'  Test set: {len(test_df):,}')

    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    train_val_df = train_val_df.reset_index(drop=True)
    for fold, (tr_idx, val_idx) in enumerate(skf.split(train_val_df, train_val_df['label'])):
        train_val_df.iloc[tr_idx].to_csv(splits_dir / f'fold_{fold}_train.csv', index=False)
        train_val_df.iloc[val_idx].to_csv(splits_dir / f'fold_{fold}_val.csv',   index=False)
        print(f'  Fold {fold}: train={len(tr_idx):,}  val={len(val_idx):,}')
    print(f'  Splits written to {splits_dir}')


# ── GCS upload ────────────────────────────────────────────────────────────────

def upload_to_gcs(out_dir: Path, bucket: str) -> None:
    print(f'\nUploading {out_dir} → gs://{bucket}/spectrograms_44100/ ...')
    subprocess.run(
        f'gcloud storage cp -r {out_dir}/* gs://{bucket}/spectrograms_44100/',
        shell=True, check=True
    )
    print('GCS upload complete.')


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir',         default='/data/spectrograms_44100')
    parser.add_argument('--raw-dir',         default='/data/raw_audio')
    parser.add_argument('--workers',         type=int, default=min(8, cpu_count()))
    parser.add_argument('--bucket',          default='')
    parser.add_argument('--skip-sonics',     action='store_true')
    parser.add_argument('--skip-fma',        action='store_true')
    parser.add_argument('--skip-fakemusic',  action='store_true')
    parser.add_argument('--skip-singfake',   action='store_true')
    args = parser.parse_args()

    out_dir        = Path(args.out_dir)
    raw_dir        = Path(args.raw_dir)
    spec_dir       = out_dir / 'spectrograms'   # FLAT directory for all .npy files
    checkpoint_dir = out_dir / '.checkpoints'
    splits_dir     = out_dir / 'splits'

    for d in [spec_dir, checkpoint_dir, raw_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print('=' * 58)
    print(f' COM748 GCP Preprocessing  —  sr={SAMPLE_RATE}  n_fft={N_FFT}')
    print(f' Workers: {args.workers}  |  Target shape: ({N_MELS}, {TARGET_FRAMES})')
    print(f' out_dir: {out_dir}')
    print('=' * 58)

    all_records: list[dict] = []

    if not args.skip_sonics:
        pairs   = prepare_sonics(raw_dir)
        records = run_dataset(pairs, 'sonics', spec_dir, checkpoint_dir, args.workers)
        all_records.extend(records)

    if not args.skip_fma:
        pairs   = prepare_fma(raw_dir)
        records = run_dataset(pairs, 'fma', spec_dir, checkpoint_dir, args.workers)
        all_records.extend(records)

    if not args.skip_fakemusic:
        pairs   = prepare_fakemusic(raw_dir)
        records = run_dataset(pairs, 'fakemusic', spec_dir, checkpoint_dir, args.workers)
        all_records.extend(records)

    if not args.skip_singfake:
        pairs   = prepare_singfake(raw_dir)
        records = run_dataset(pairs, 'singfake', spec_dir, checkpoint_dir, args.workers)
        all_records.extend(records)

    # ── Build metadata.csv — merge with existing to support incremental runs ──
    # When --skip-sonics / --skip-fma etc. are used, all_records only contains
    # the datasets that ran this session. Merge with the existing CSV so we never
    # lose records from previous phases.
    meta_path = out_dir / 'metadata.csv'
    df_this   = pd.DataFrame(all_records)
    if meta_path.exists() and len(df_this) > 0:
        df_prev = pd.read_csv(meta_path)
        df_new  = pd.concat([df_prev, df_this], ignore_index=True) \
                    .drop_duplicates(subset='filepath', keep='last')
        print(f' Merging: {len(df_prev):,} previous + {len(df_this):,} new → {len(df_new):,} total')
    elif len(df_this) > 0:
        df_new = df_this.drop_duplicates(subset='filepath', keep='last')
    else:
        df_new = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame()
    df_new.to_csv(meta_path, index=False)

    print(f'\n{"="*58}')
    print(f' metadata.csv  →  {len(df_new):,} total rows')
    print(f' Real: {(df_new.label==0).sum():,}  |  Fake: {(df_new.label==1).sum():,}')
    if 'source_dataset' in df_new.columns:
        print(df_new.groupby('source_dataset')['label'].value_counts()
                    .unstack(fill_value=0).to_string())

    # ── Sanity check .npy shapes ──────────────────────────────────────────────
    npy_files = list(spec_dir.glob('*.npy'))
    print(f'\n Total .npy files: {len(npy_files):,}')
    if npy_files:
        import random
        sample = random.sample(npy_files, min(50, len(npy_files)))
        bad    = [f for f in sample if np.load(f).shape != (N_MELS, TARGET_FRAMES)]
        print(f' Shape check (50 files): {"ALL CORRECT ✓" if not bad else f"{len(bad)} wrong shapes!"}')

    # ── Build k-fold splits ───────────────────────────────────────────────────
    build_splits(meta_path, splits_dir)

    # ── Upload to GCS ─────────────────────────────────────────────────────────
    if args.bucket:
        upload_to_gcs(out_dir, args.bucket)

    print(f'\n{"="*58}')
    print(' DONE. Raw audio kept at:', raw_dir)
    print(' Spectrograms at:        ', spec_dir)
    if args.bucket:
        print(f' GCS:  gs://{args.bucket}/spectrograms_44100/')
    print('=' * 58)


if __name__ == '__main__':
    main()
