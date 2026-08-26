from __future__ import annotations

import pytest
from pathlib import Path
import asyncio
import json
import joblib
import numpy as np
import pandas as pd
import subprocess
from fastapi import HTTPException

from api.data import dataset_summary, dicom_png_data_url, dicom_series_preview, list_studies, study_preview
from api.image_features import FeatureConfig, feature_count, study_feature_vector
from api.model import KneeModel, build_insights
from api.schema import LABELS, VoiceExplanationRequest
from api.voice import synthesize_voice_explanation


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"


def test_dataset_contract_matches_competition_metadata():
    payload = dataset_summary(DATA_DIR).model_dump()

    assert payload["train_rows"] == 4407
    assert payload["train_series_rows"] == 24371
    assert payload["test_rows"] == 3
    assert payload["test_series_rows"] == 15
    assert payload["sample_submission_rows"] == 3
    assert payload["labels"] == LABELS
    assert payload["studies_with_reports"] == 4407


def test_study_listing_exposes_reports_and_labels():
    rows = list_studies(DATA_DIR, limit=3)

    assert len(rows) == 3
    assert "StudyInstanceUID" in rows[0]
    assert "Report" in rows[0]
    for label in LABELS:
        assert label in rows[0]
    json.dumps(rows, allow_nan=False)


def test_study_preview_is_strict_json_for_unlabeled_rows():
    train = pd.read_csv(DATA_DIR / "train.csv")
    unlabeled = train[train[LABELS].isna().any(axis=1)].iloc[0]

    payload = study_preview(DATA_DIR, str(unlabeled["StudyInstanceUID"])).model_dump()

    json.dumps(payload, allow_nan=False)
    assert set(payload["labels"]) == set(LABELS)


def test_prediction_contract_returns_all_labels_in_probability_range():
    model = KneeModel(ROOT / "models" / "report_baseline.joblib")
    payload = model.predict(
        "MRI knee shows joint effusion and medial meniscus tear. ACL intact. No fracture."
    ).model_dump()

    assert set(payload["predictions"]) == set(LABELS)
    assert payload["model_name"] in {"report_text_baseline", "keyword_fallback"}
    assert isinstance(payload["insights"], list)
    for value in payload["predictions"].values():
        assert 0 <= value <= 1


def test_cnn_artifact_reports_cnn_model_when_present():
    artifact_path = ROOT / "models" / "cnn_embedding_baseline.joblib"
    if not artifact_path.exists():
        pytest.skip("CNN embedding model has not been trained.")
    artifact = joblib.load(artifact_path)

    assert artifact["model_type"] == "dicom_cnn_embedding_baseline"
    assert set(artifact["models"]) == set(LABELS)
    assert artifact["feature_config"].model_name


def test_voice_explanation_requires_clinician_approval():
    with pytest.raises(HTTPException) as exc:
        asyncio.run(synthesize_voice_explanation(
            VoiceExplanationRequest(
                script="This is a clinician prepared explanation for the patient.",
                clinician_approved=False,
            ),
            api_key="test-key",
            voice_id="test-voice",
            model_id="eleven_multilingual_v2",
        ))

    assert exc.value.status_code == 400


def test_voice_explanation_reports_missing_elevenlabs_key():
    with pytest.raises(HTTPException) as exc:
        asyncio.run(synthesize_voice_explanation(
            VoiceExplanationRequest(
                script="This is a clinician prepared explanation for the patient.",
                clinician_approved=True,
            ),
            api_key="",
            voice_id="test-voice",
            model_id="eleven_multilingual_v2",
        ))

    assert exc.value.status_code == 503


def test_diagnosis_insight_includes_evidence_and_review_step():
    predictions = {label: 0.05 for label in LABELS}
    predictions["Effusion"] = 0.81

    insights = build_insights("There is a moderate joint effusion.", predictions)

    assert insights[0].label == "Effusion"
    assert insights[0].severity == "high"
    assert insights[0].summary_ar
    assert insights[0].why_it_matters
    assert insights[0].why_it_matters_ar
    assert insights[0].evidence
    assert "suprapatellar" in insights[0].next_step.lower()
    assert insights[0].next_step_ar


def test_submission_export_schema_is_kaggle_compatible():
    row = {"StudyInstanceUID": "synthetic-study"}
    row.update({label: 0.5 for label in LABELS})
    frame = pd.DataFrame([row], columns=["StudyInstanceUID", *LABELS])
    csv_text = frame.to_csv(index=False)

    expected_header = ",".join(["StudyInstanceUID", *LABELS])
    assert csv_text.splitlines()[0] == expected_header
    assert "synthetic-study" in csv_text


def test_weak_report_labels_expand_training_rows_when_generated():
    path = ROOT / "data" / "processed" / "train_report_weak_labels.csv"
    if not path.exists():
        pytest.skip("Weak report labels have not been generated.")

    frame = pd.read_csv(path)

    assert len(frame) == 4407
    assert set(frame["label_source"]) == {"gold", "weak_report"}
    assert int((frame["label_source"] == "gold").sum()) == 58
    assert frame[LABELS].notna().all().all()


def test_finetune_script_exposes_gpu_training_options():
    result = subprocess.run(
        [
            str(ROOT.parent / "rsna-knee-app-venv" / "bin" / "python"),
            "scripts/train_2p5d_finetune.py",
            "--help",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "--device" in result.stdout
    assert "--gold-validation" in result.stdout
    assert "--submission" in result.stdout


def test_dicom_preview_returns_png_data_url_for_sample_file():
    dicom_files = sorted(DATA_DIR.glob("*.dcm"))
    if not dicom_files:
        pytest.skip("No local DICOM sample downloaded.")

    assert dicom_png_data_url(dicom_files[0]).startswith("data:image/png;base64,")


def test_extracted_series_preview_returns_middle_slice():
    series = pd.read_csv(DATA_DIR / "train_series.csv").iloc[0]
    folder = DATA_DIR / "train_series" / series["StudyInstanceUID"] / series["SeriesInstanceUID"]
    if not folder.exists():
        pytest.skip("Full DICOM dataset is still extracting.")

    preview = dicom_series_preview(
        DATA_DIR,
        series["StudyInstanceUID"],
        series["SeriesInstanceUID"],
    )

    assert preview.image.startswith("data:image/png;base64,")
    assert preview.slice_count > 0
    assert 0 <= preview.selected_index < preview.slice_count


def test_image_feature_vector_has_stable_competition_shape():
    train = pd.read_csv(DATA_DIR / "train.csv")
    series = pd.read_csv(DATA_DIR / "train_series.csv")
    labeled = train.dropna(subset=LABELS, how="any")
    if labeled.empty:
        pytest.skip("No labeled training rows available.")

    config = FeatureConfig(image_size=16, slices_per_series=1)
    vector = study_feature_vector(
        DATA_DIR,
        "train",
        str(labeled.iloc[0]["StudyInstanceUID"]),
        series,
        config,
    )

    assert vector.shape == (feature_count(config),)
    assert vector.dtype.name == "float32"
    assert np.isfinite(vector).all()
