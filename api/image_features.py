from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import pandas as pd
import pydicom
from PIL import Image


PLANES = ("Axial", "Coronal", "Sagittal")


@dataclass(frozen=True)
class FeatureConfig:
    image_size: int = 32
    slices_per_series: int = 5


def study_feature_vector(
    data_dir: Path,
    split: str,
    study_uid: str,
    series_table: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
) -> np.ndarray:
    rows = series_table[series_table["StudyInstanceUID"] == study_uid]
    plane_blocks: list[np.ndarray] = []
    meta_features: list[float] = []

    for plane in PLANES:
        plane_rows = rows[rows["Anatomical_Plane"] == plane]
        images = []
        fluid_count = 0
        fat_sat_count = 0
        slice_count = 0

        for _, row in plane_rows.iterrows():
            series_uid = str(row["SeriesInstanceUID"])
            folder = data_dir / f"{split}_series" / study_uid / series_uid
            paths = ordered_dicom_paths(folder)
            if not paths:
                continue
            slice_count += len(paths)
            fluid_count += int(row.get("Fluid_Sensitive", 0) or 0)
            fat_sat_count += int(row.get("Fat_Suppression", 0) or 0)
            for path in sample_paths(paths, config.slices_per_series):
                image = read_dicom_image(path, config.image_size)
                if image is not None:
                    images.append(image)

        if images:
            stack = np.stack(images, axis=0)
            plane_blocks.append(stack.mean(axis=0).reshape(-1))
            plane_blocks.append(stack.std(axis=0).reshape(-1))
        else:
            zero = np.zeros(config.image_size * config.image_size, dtype=np.float32)
            plane_blocks.append(zero)
            plane_blocks.append(zero)

        meta_features.extend(
            [
                math.log1p(float(len(plane_rows))),
                math.log1p(float(slice_count)),
                float(fluid_count),
                float(fat_sat_count),
            ]
        )

    return np.concatenate([*plane_blocks, np.asarray(meta_features, dtype=np.float32)]).astype(np.float32)


def build_feature_matrix(
    data_dir: Path,
    split: str,
    study_uids: list[str],
    series_table: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
) -> np.ndarray:
    rows = [
        study_feature_vector(data_dir, split, study_uid, series_table, config)
        for study_uid in study_uids
    ]
    if not rows:
        return np.empty((0, feature_count(config)), dtype=np.float32)
    return np.stack(rows, axis=0)


def feature_count(config: FeatureConfig = FeatureConfig()) -> int:
    return len(PLANES) * 2 * config.image_size * config.image_size + len(PLANES) * 4


def ordered_dicom_paths(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("*.dcm"))
    if len(paths) <= 1:
        return paths

    sortable = []
    for index, path in enumerate(paths):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            position = getattr(ds, "ImagePositionPatient", None)
            if position is not None and len(position) >= 3:
                key = float(position[2])
            else:
                key = float(getattr(ds, "InstanceNumber", index))
        except Exception:
            key = float(index)
        sortable.append((key, str(path), path))
    return [path for _, _, path in sorted(sortable)]


def sample_paths(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return paths
    indexes = np.linspace(0, len(paths) - 1, count).round().astype(int)
    return [paths[int(index)] for index in indexes]


def read_dicom_image(path: Path, image_size: int) -> np.ndarray | None:
    try:
        ds = pydicom.dcmread(path, force=True)
        pixels = ds.pixel_array.astype(np.float32)
    except Exception:
        return None

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    pixels = pixels * slope + intercept
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixels = pixels.max() - pixels

    lo, hi = np.percentile(pixels, [1, 99])
    if hi <= lo:
        lo, hi = float(pixels.min()), float(pixels.max())
    if hi > lo:
        pixels = np.clip((pixels - lo) / (hi - lo), 0, 1)
    else:
        pixels = np.zeros_like(pixels, dtype=np.float32)

    image = Image.fromarray(np.uint8(pixels * 255))
    image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0
