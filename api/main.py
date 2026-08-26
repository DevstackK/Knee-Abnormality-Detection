from pathlib import Path
import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import pandas as pd

from .config import get_settings
from .data import dataset_summary, dicom_png_data_url, dicom_series_preview, list_studies, study_preview
from .model import KneeModel
from .schema import LABELS, PredictionRequest, PredictionResponse, VoiceExplanationRequest
from .voice import synthesize_voice_explanation


settings = get_settings()
app = FastAPI(title="RSNA Knee AI Workbench", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.allowed_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)
model = KneeModel(Path("__missing_model__")) if os.getenv("RSNA_SKIP_MODEL_LOAD") == "1" else KneeModel(settings.model_path)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model_ready": model.ready}


@app.get("/api/dataset")
def get_dataset():
    return dataset_summary(settings.data_dir)


@app.get("/api/studies")
def get_studies(limit: int = 50):
    return list_studies(settings.data_dir, limit=limit)


@app.get("/api/studies/{study_uid}")
def get_study(study_uid: str):
    return study_preview(settings.data_dir, study_uid)


@app.get("/api/studies/{study_uid}/series/{series_uid}/dicom-preview")
def get_study_dicom_preview(study_uid: str, series_uid: str, split: str = "train", index: int | None = None):
    try:
        return dicom_series_preview(settings.data_dir, study_uid, series_uid, split=split, index=index)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    return model.predict(
        payload.report,
        payload.series_metadata,
        study_uid=payload.study_uid,
        data_dir=settings.data_dir,
    )


@app.post("/api/dicom-preview")
async def dicom_preview(file: UploadFile = File(...)):
    suffix = Path(file.filename or "image.dcm").suffix or ".dcm"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        try:
            return {"image": dicom_png_data_url(Path(tmp.name))}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse DICOM file: {exc}") from exc


@app.post("/api/submission")
def create_submission(predictions: list[dict]):
    rows = []
    for item in predictions:
        study_uid = item.get("StudyInstanceUID") or item.get("study_uid")
        if not study_uid:
            raise HTTPException(status_code=400, detail="Every row needs StudyInstanceUID.")
        row = {"StudyInstanceUID": study_uid}
        for label in LABELS:
            row[label] = float(item.get(label, 0.5))
        rows.append(row)

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "submission.csv"
    pd.DataFrame(rows, columns=["StudyInstanceUID", *LABELS]).to_csv(out_path, index=False)
    return FileResponse(out_path, filename="submission.csv", media_type="text/csv")


@app.post("/api/voice/explanation")
async def create_voice_explanation(payload: VoiceExplanationRequest):
    audio = await synthesize_voice_explanation(
        payload,
        settings.elevenlabs_api_key,
        settings.elevenlabs_voice_id,
        settings.elevenlabs_model_id,
    )
    return Response(content=audio, media_type="audio/mpeg")


static_dir = Path("static")
if static_dir.exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
