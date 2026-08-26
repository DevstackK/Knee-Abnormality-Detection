from __future__ import annotations

from pathlib import Path
import base64
import io
import os
import math

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

from .schema import DicomSeriesPreview, LABELS, DatasetSummary, StudyPreview


CSV_NAMES = {
    "train": "train.csv",
    "train_series": "train_series.csv",
    "test": "test.csv",
    "test_series": "test_series.csv",
    "sample_submission": "sample_submission.csv",
}


def _read_csv(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / CSV_NAMES[name]
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {key: _read_csv(data_dir, key) for key in CSV_NAMES}


def dataset_summary(data_dir: Path) -> DatasetSummary:
    tables = load_tables(data_dir)
    train = tables["train"]
    report_count = int(train["Report"].notna().sum()) if "Report" in train else 0
    dicom_count = count_dicoms(data_dir)
    return DatasetSummary(
        data_dir=str(data_dir.resolve()),
        train_rows=len(train),
        train_series_rows=len(tables["train_series"]),
        test_rows=len(tables["test"]),
        test_series_rows=len(tables["test_series"]),
        sample_submission_rows=len(tables["sample_submission"]),
        labels=LABELS,
        studies_with_reports=report_count,
        dicom_files_present=dicom_count,
    )


def count_dicoms(data_dir: Path, limit: int = 10000) -> int:
    count = 0
    scan_roots = [data_dir]
    for child in ("train_series", "test_series"):
        path = data_dir / child
        if path.exists():
            scan_roots.append(path)

    for root in scan_roots:
        for current, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if not name.startswith(".")]
            for filename in files:
                if filename.endswith(".dcm"):
                    count += 1
                    if count >= limit:
                        return count
            if root == data_dir:
                dirs[:] = [name for name in dirs if name in {"train_series", "test_series"}]
    return count


def study_preview(data_dir: Path, study_uid: str) -> StudyPreview:
    tables = load_tables(data_dir)
    train = tables["train"]
    train_series = tables["train_series"]
    row = train[train["StudyInstanceUID"] == study_uid] if not train.empty else pd.DataFrame()
    series_rows = (
        train_series[train_series["StudyInstanceUID"] == study_uid]
        if not train_series.empty
        else pd.DataFrame()
    )
    report = None if row.empty or "Report" not in row else str(row.iloc[0]["Report"])
    labels = {label: None for label in LABELS}
    if not row.empty:
        labels = {
            label: clean_json_value(row.iloc[0][label]) if label in row else None
            for label in LABELS
        }
    return StudyPreview(
        study_uid=study_uid,
        report=report,
        series_count=len(series_rows),
        series=[
            {key: clean_json_value(value) for key, value in row.items()}
            for row in series_rows.to_dict(orient="records")
        ],
        labels=labels,
    )


def dicom_series_preview(
    data_dir: Path,
    study_uid: str,
    series_uid: str,
    split: str = "train",
    index: int | None = None,
) -> DicomSeriesPreview:
    if split not in {"train", "test"}:
        raise FileNotFoundError("Unsupported DICOM split.")

    series_key = f"{split}_series"
    series_table = _read_csv(data_dir, series_key)
    if series_table.empty:
        raise FileNotFoundError("Series metadata is not available.")

    matches = series_table[
        (series_table["StudyInstanceUID"] == study_uid)
        & (series_table["SeriesInstanceUID"] == series_uid)
    ]
    if matches.empty:
        raise FileNotFoundError("Series was not found in metadata.")

    folder = data_dir / series_key / study_uid / series_uid
    dicom_files = sorted(folder.glob("*.dcm"))
    if not dicom_files:
        raise FileNotFoundError("No DICOM slices are extracted for this series.")

    selected_index = len(dicom_files) // 2 if index is None else max(0, min(index, len(dicom_files) - 1))
    row = matches.iloc[0]
    return DicomSeriesPreview(
        study_uid=study_uid,
        series_uid=series_uid,
        description=clean_json_value(row.get("series_description")),
        split=split,
        slice_count=len(dicom_files),
        selected_index=selected_index,
        image=dicom_png_data_url(dicom_files[selected_index]),
    )


def list_studies(data_dir: Path, limit: int = 50) -> list[dict]:
    train = _read_csv(data_dir, "train")
    if train.empty:
        return []
    columns = ["StudyInstanceUID", "Report", *LABELS]
    rows = train[columns].head(limit).to_dict(orient="records")
    return [{key: clean_json_value(value) for key, value in row.items()} for row in rows]


def clean_json_value(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return None
    return value


def dicom_png_data_url(path: Path) -> str:
    ds = pydicom.dcmread(path)
    pixels = ds.pixel_array.astype(np.float32)
    pixels -= pixels.min()
    max_value = pixels.max()
    if max_value > 0:
        pixels /= max_value
    image = Image.fromarray(np.uint8(pixels * 255)).convert("L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
