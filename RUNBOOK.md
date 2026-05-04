# COM748 — Operations Runbook

Everything you need to run, monitor, and manage this project yourself.
All commands assume you are in the project root (the cloned repository directory).

---

## 1. Local Environment

### Activate the Python virtual environment
```bash
cd <project-root>
source .venv/bin/activate
```
Always activate before running any Python script or `kaggle` command.

### Deactivate
```bash
deactivate
```

---

## 2. Gradio App (Local Demo)

### Start
```bash
cd <project-root>
source .venv/bin/activate
python app/app.py
```
Opens at **http://localhost:7860**

### Stop
Find and kill the process:
```bash
ps aux | grep "app.py" | grep -v grep
# Note the PID (second column), then:
kill <PID>
```
Or kill by port:
```bash
lsof -ti :7860 | xargs kill
```

### Check if running
```bash
ps aux | grep "app.py" | grep -v grep
```

---

## 3. Git / Branch Management

### Check current status
```bash
git status
git log --oneline -5
```

### Push changes to stage (do this after EVERY code change)
```bash
git add <file>
git commit -m "your message"
git push origin stage
```

### Switch to stage branch (if not already on it)
```bash
git checkout stage
```

---

## 4. Kaggle — Kernel Management

All Kaggle commands require the venv activated (`.venv/bin/kaggle` is the binary).

### Check kernel status
```bash
kaggle kernels status sundarsrst/com748-wav2vec2-training
kaggle kernels status sundarsrst/com748-deepfake-training
```

### Push notebook to Kaggle (triggers a new run)
```bash
# Wav2Vec2 training kernel
kaggle kernels push -p notebooks/wav2vec2_kernel/

# ResNet-18 training kernel
kaggle kernels push -p notebooks/
```

### Get kernel output / logs
```bash
# Download output files to a directory
# ⚠️ ALWAYS use -p to specify a path — omitting it downloads into the current
#    directory and creates a duplicate COM748/ folder inside the project root
kaggle kernels output sundarsrst/com748-wav2vec2-training -p /tmp/output_dir

# View logs via Python (shows stdout/stderr from training)
python3 -c "
import kaggle, json
api = kaggle.api
api.authenticate()
result = api.kernel_output('sundarsrst', 'com748-wav2vec2-training')
log = result.get('logNullable', '')
entries = json.loads(log)
for e in entries:
    if e.get('stream_name') == 'stdout':
        print(e['data'], end='')
"
```

### List your kernels
```bash
kaggle kernels list --user sundarsrst --mine
```

### Download a Kaggle dataset
```bash
# Wav2Vec2 checkpoints (after training completes)
kaggle datasets download sundarsrst/com748-wav2vec2-checkpoints \
  -p outputs/checkpoints/v12/ --unzip

# Spectrograms dataset
kaggle datasets download sundarsrst/com748-deepfake-music-spectrograms \
  -p data/ --unzip
```

### List dataset files
```bash
kaggle datasets files sundarsrst/com748-wav2vec2-checkpoints
kaggle datasets files sundarsrst/com748-wav2vec2-waveforms
```

---

## 5. GCP VM Management

**VM name:** `com748-preprocess` (or `com748-preprocess`)
**Zone:** `europe-west2-b` (or `europe-west2-b` — check gcloud list)
**Project:** `com748`

> ⚠️ The VM costs ~$0.42/hour when running. Always stop it when not in use.

### List VMs and their status
```bash
gcloud compute instances list --project=com748
```

### Start VM
```bash
gcloud compute instances start com748-preprocess \
  --zone=europe-west2-b --project=com748
```

### Stop VM (DO THIS when done — saves money)
```bash
gcloud compute instances stop com748-preprocess \
  --zone=europe-west2-b --project=com748
```

### SSH into VM
```bash
gcloud compute ssh com748-preprocess \
  --zone=europe-west2-b --project=com748
```

### Run a long command on VM without SSH timeout (nohup pattern)
```bash
# SSH in, then:
nohup python3 your_script.py > output.log 2>&1 &
disown $!
# Now you can disconnect — the script keeps running
```

### Check if a script is still running on VM
```bash
# SSH in, then:
ps aux | grep python
tail -f output.log   # watch live log output
```

### Copy files from VM to local
```bash
gcloud compute scp com748-preprocess:/path/to/file ./local/path \
  --zone=europe-west2-b --project=com748
```

---

## 6. Local Training (ResNet-18)

```bash
cd <project-root>
source .venv/bin/activate

# Full training (5-fold CV)
python scripts/train.py --config configs/cnn_resnet18.yaml

# Debug run (fast sanity check — 100 samples, 1 fold, 2 epochs)
python scripts/train.py --config configs/cnn_resnet18.yaml --debug

# Wav2Vec2 (requires precomputed waveforms)
python scripts/train.py --config configs/transformer_wav2vec2.yaml
```

Checkpoints saved to:
- ResNet-18: `outputs/checkpoints/` (or `v35/`, `v39/` subfolders)
- Wav2Vec2: `outputs/checkpoints/v12/`

---

## 7. OOD Evaluation (Out-of-Distribution — Suno vs Kevin MacLeod)

```bash
source .venv/bin/activate
python scripts/ood_eval.py
```

Results saved to `outputs/ood_eval_results.csv` and `outputs/cross_generator_results.txt`

---

## 8. XAI Analysis (Grad-CAM + SHAP)

```bash
source .venv/bin/activate

# In-distribution test set
python scripts/explain.py

# OOD set (Suno + Kevin MacLeod)
python scripts/xai_ood.py
```

Results saved to `outputs/xai/ood/`

---

## 9. Downloading Wav2Vec2 Checkpoints After Training

After Kaggle kernel completes and pushes to `sundarsrst/com748-wav2vec2-checkpoints`:

```bash
cd <project-root>
source .venv/bin/activate

# Create destination directory
mkdir -p outputs/checkpoints/v12

# Download and unzip
kaggle datasets download sundarsrst/com748-wav2vec2-checkpoints \
  -p outputs/checkpoints/v12/ --unzip

# Verify
ls outputs/checkpoints/v12/
# Should see: wav2vec2_fold0_best.pt  wav2vec2_fold1_best.pt  wav2vec2_fold2_best.pt
```

Once downloaded, the Gradio app will load Wav2Vec2 automatically when you select it.

---

## 10. Monitoring Kaggle Training (Logs)

Quick one-liner to watch just the training metrics:

```bash
source .venv/bin/activate
python3 -c "
import kaggle, json
api = kaggle.api; api.authenticate()
result = api.kernel_output('sundarsrst', 'com748-wav2vec2-training')
entries = json.loads(result.get('logNullable', '[]'))
for e in entries:
    if e.get('stream_name') == 'stdout':
        d = e['data']
        if any(x in d for x in ['Fold','Epoch','val_f1','val_loss','best val','aggregate','Error']):
            print(d, end='')
"
```

---

## 11. Check Port Usage

```bash
# See what's using port 7860 (Gradio)
lsof -i :7860

# Kill whatever is on port 7860
lsof -ti :7860 | xargs kill
```

---

## 12. MLflow — View Training Metrics Locally

```bash
source .venv/bin/activate
mlflow ui --backend-store-uri mlruns/
# Opens at http://localhost:5000
```

Stop with `Ctrl+C`.

---

## 13. Project File Structure (Key Paths)

```
COM748/
├── app/
│   ├── app.py              # Gradio UI — run with: python app/app.py
│   └── inference.py        # Model inference logic
├── configs/
│   ├── base.yaml           # Shared training config
│   ├── cnn_resnet18.yaml   # ResNet-18 config
│   └── transformer_wav2vec2.yaml  # Wav2Vec2 config
├── data/
│   └── ood_eval/           # 17 Suno fake + 18 Kevin MacLeod real (gitignored)
├── notebooks/
│   ├── kaggle_training_wav2vec2.ipynb  # Wav2Vec2 Kaggle kernel
│   └── wav2vec2_kernel/kernel-metadata.json
├── outputs/
│   ├── checkpoints/        # Trained model weights (.pt files)
│   │   ├── v35/            # ResNet-18 v35 (5 folds)
│   │   ├── v39/            # ResNet-18 v39 (5 folds)
│   │   └── v12/    # Wav2Vec2 (3 folds) — download from Kaggle
│   ├── metrics/            # JSON results files
│   └── xai/ood/            # Grad-CAM + SHAP outputs
├── report/                 # IEEE paper LaTeX source
├── scripts/
│   ├── train.py            # Main training entry point
│   ├── ood_eval.py         # Cross-generator evaluation
│   └── xai_ood.py          # XAI on OOD samples
└── src/                    # Model, training, XAI source code
```

---

## 14. Quick Reference — Most Used Commands

| Task | Command |
|------|---------|
| Activate venv | `source .venv/bin/activate` |
| Start Gradio app | `python app/app.py` |
| Stop Gradio app | `lsof -ti :7860 \| xargs kill` |
| Push to stage | `git add . && git commit -m "msg" && git push origin stage` |
| Check Kaggle kernel | `kaggle kernels status sundarsrst/com748-wav2vec2-training` |
| Push Kaggle kernel | `kaggle kernels push -p notebooks/wav2vec2_kernel/` |
| Stop GCP VM | `gcloud compute instances stop com748-preprocess --zone=europe-west2-b --project=com748` |
| Download Wav2Vec2 checkpoints | `kaggle datasets download sundarsrst/com748-wav2vec2-checkpoints -p outputs/checkpoints/v12/ --unzip` |
| Run OOD eval | `python scripts/ood_eval.py` |
| View MLflow UI | `mlflow ui --backend-store-uri mlruns/` |
