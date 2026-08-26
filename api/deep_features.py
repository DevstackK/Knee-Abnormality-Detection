from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import pandas as pd
import torch
import timm

from .image_features import PLANES, ordered_dicom_paths, read_dicom_image, sample_paths


@dataclass(frozen=True)
class DeepFeatureConfig:
    model_name: str = "efficientnet_b0.ra_in1k"
    image_size: int = 224
    slices_per_series: int = 3
    batch_size: int = 16


class TimmSliceEncoder:
    def __init__(self, model_name: str, device: str = "cpu", pretrained: bool = True):
        self.device = torch.device(device)
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.model.eval().to(self.device)
        self.num_features = int(getattr(self.model, "num_features", 0))
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode_paths(self, paths: list[Path], image_size: int, batch_size: int) -> np.ndarray:
        batches = []
        tensors = []
        for path in paths:
            image = read_dicom_image(path, image_size)
            if image is None:
                continue
            tensor = torch.from_numpy(image).float().unsqueeze(0).repeat(3, 1, 1)
            tensors.append(tensor)
            if len(tensors) >= batch_size:
                batches.append(self._encode_batch(tensors))
                tensors = []
        if tensors:
            batches.append(self._encode_batch(tensors))
        if not batches:
            return np.empty((0, self.num_features), dtype=np.float32)
        return np.concatenate(batches, axis=0)

    def _encode_batch(self, tensors: list[torch.Tensor]) -> np.ndarray:
        batch = torch.stack(tensors, dim=0)
        batch = (batch - self.mean) / self.std
        features = self.model(batch.to(self.device)).detach().cpu().numpy()
        return features.astype(np.float32)


def study_deep_feature_vector(
    data_dir: Path,
    split: str,
    study_uid: str,
    series_table: pd.DataFrame,
    encoder: TimmSliceEncoder,
    config: DeepFeatureConfig,
) -> np.ndarray:
    rows = series_table[series_table["StudyInstanceUID"] == study_uid]
    plane_blocks: list[np.ndarray] = []
    meta_features: list[float] = []

    for plane in PLANES:
        plane_rows = rows[rows["Anatomical_Plane"] == plane]
        paths: list[Path] = []
        fluid_count = 0
        fat_sat_count = 0
        slice_count = 0

        for _, row in plane_rows.iterrows():
            series_uid = str(row["SeriesInstanceUID"])
            folder = data_dir / f"{split}_series" / study_uid / series_uid
            series_paths = ordered_dicom_paths(folder)
            if not series_paths:
                continue
            slice_count += len(series_paths)
            fluid_count += int(row.get("Fluid_Sensitive", 0) or 0)
            fat_sat_count += int(row.get("Fat_Suppression", 0) or 0)
            paths.extend(sample_paths(series_paths, config.slices_per_series))

        embeddings = encoder.encode_paths(paths, config.image_size, config.batch_size)
        if len(embeddings):
            plane_blocks.append(embeddings.mean(axis=0))
            plane_blocks.append(embeddings.std(axis=0))
        else:
            zero = np.zeros(encoder.num_features, dtype=np.float32)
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


def build_deep_feature_matrix(
    data_dir: Path,
    split: str,
    study_uids: list[str],
    series_table: pd.DataFrame,
    encoder: TimmSliceEncoder,
    config: DeepFeatureConfig,
    progress_every: int = 0,
) -> np.ndarray:
    rows = []
    total = len(study_uids)
    for index, study_uid in enumerate(study_uids, start=1):
        rows.append(study_deep_feature_vector(data_dir, split, study_uid, series_table, encoder, config))
        if progress_every and (index == 1 or index % progress_every == 0 or index == total):
            print(f"  {split} embeddings: {index}/{total} studies", flush=True)
    if not rows:
        return np.empty((0, deep_feature_count(encoder.num_features)), dtype=np.float32)
    return np.stack(rows, axis=0)


def deep_feature_count(num_features: int) -> int:
    return len(PLANES) * 2 * num_features + len(PLANES) * 4
