# RSNA Knee AI Workbench

Production-oriented research app for the RSNA Knee Abnormality Detection Kaggle competition.

The app includes:

- React/Vite clinical workbench UI.
- FastAPI backend with dataset inventory, prediction, DICOM preview, and submission export endpoints.
- Kaggle download scripts for metadata or full image data.
- A report-text baseline trainer for quick end-to-end validation.
- Docker packaging for repeatable deployment.

This is a research/competition tool, not a diagnostic medical device.

## Run Locally

```bash
npm install
../rsna-knee-app-venv/bin/pip install -r requirements.txt
npm run api
npm run dev
```

Open `http://localhost:5173`.

To run the included synthetic sample dataset instead of the full Kaggle data:

```bash
RSNA_DATA_DIR=data/sample npm run api
npm run dev
```

## Data

CSV metadata is expected in `data/raw`:

- `train.csv`
- `train_series.csv`
- `test.csv`
- `test_series.csv`
- `sample_submission.csv`

Download:

```bash
npm run download:metadata
npm run download:all
```

Download from a MEGA archive instead:

```bash
MEGA_URL="https://mega.nz/..." npm run download:mega
```

The MEGA downloader requires MEGAcmd's `mega-get` command. By default it writes to
`data/raw`; pass a destination as the second argument if needed:

```bash
bash scripts/download_mega.sh "https://mega.nz/..." data/raw
```

If MEGAcmd is not installed system-wide, the script also checks for a local
extract at `../megacmd-local`.

Upload local data to your MEGA account:

```bash
mega-login your-email@example.com
npm run upload:mega -- data/raw /rsna-knee-data
```

Uploads require a writable path in a logged-in MEGA account. Public folder URLs
such as `https://mega.nz/folder/...` are download/share links, not writable
remote paths for `mega-put`.

## Train Baseline

```bash
npm run train:reports
```

The baseline uses only `Report` text and is intended as an API contract and deployment smoke test. A competitive model should replace `api/model.py` with a multimodal DICOM model.

## Train Image Submission Baseline

```bash
npm run train:image
```

This trains a DICOM image baseline from sampled slices across axial, coronal, and sagittal series, reports validation log-loss/AUC, saves `models/image_baseline.joblib`, and writes `data/processed/image_submission.csv`.

The current local labels cover only the labeled rows in `train.csv`, so validation is noisy. Treat this as the competition pipeline and first image baseline; for leaderboard performance, replace the handcrafted image features in `api/image_features.py` with CNN or ViT embeddings while keeping the saved artifact and submission contract.

## Train Pretrained CNN Embedding Baseline

```bash
npm run train:cnn
```

This uses a pretrained `timm` EfficientNet encoder to embed sampled DICOM slices, aggregates embeddings by anatomical plane, trains one calibrated classifier per competition label, saves `models/cnn_embedding_baseline.joblib`, and writes `data/processed/cnn_submission.csv`.

The API serves the CNN artifact by default. Override with `RSNA_MODEL_PATH=models/image_baseline.joblib` if you need the lighter handcrafted baseline.

## Expand Labels from Reports

Only a small subset of the local training metadata includes gold labels. To create weak labels from the report text:

```bash
npm run labels:weak
```

This writes:

```text
data/processed/train_report_weak_labels.csv
```

The file preserves gold labels where present and fills the remaining studies with deterministic report-derived pseudo-labels. These are useful for pretraining, bootstrapping, and competition experiments, but they are not expert ground truth.

Train with the expanded weak-label file:

```bash
npm run train:image:weak
npm run train:cnn:weak
```

GPU usage:

```bash
../rsna-knee-app-venv/bin/python -c "import torch; print(torch.cuda.is_available())"
../rsna-knee-app-venv/bin/python scripts/train_cnn_embedding_baseline.py --device cuda --submission --labels-csv data/processed/train_report_weak_labels.csv --classifier extratrees --gold-validation
```

The CNN trainer defaults to `--device auto`, so it uses CUDA when PyTorch can see an NVIDIA GPU and falls back to CPU otherwise.

## Fine-Tune a 2.5D Model

For a serious leaderboard attempt, use the fine-tuning path instead of frozen CNN embeddings:

```bash
npm run train:finetune
```

On a CUDA-capable laptop:

```bash
npm run train:finetune:gpu
```

This trains an EfficientNet model end-to-end from 2.5D study tensors built from axial, coronal, and sagittal slices. It saves:

```text
models/finetuned_2p5d.pt
data/processed/finetuned_2p5d_submission.csv
```

For winning-level experiments, increase epochs, try larger models such as `convnext_tiny.in12k_ft_in1k` or Swin/ViT models from `timm`, and ensemble multiple seeds/models. GPU is strongly recommended.

## Clinician-Approved Voice Assistant

The workbench includes a patient voice review panel. The workflow is deliberately clinician-controlled:

1. The AI suggests findings from the knee MRI.
2. The radiologist reviews the images and edits the patient explanation draft.
3. The radiologist checks "Clinician Approved".
4. The backend sends only the approved script text to ElevenLabs for text-to-speech.

Configure ElevenLabs on the backend:

```bash
cp .env.example .env
# edit .env and set ELEVENLABS_API_KEY
npm run api
npm run dev
```

Optional settings:

```bash
ELEVENLABS_VOICE_ID=JBFqnCBsd6RMkjVDRZzb
ELEVENLABS_MODEL_ID=eleven_multilingual_v2
```

Do not send raw DICOMs, patient identifiers, or unapproved diagnostic statements to third-party voice services.
