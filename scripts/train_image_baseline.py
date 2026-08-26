from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.image_features import FeatureConfig, build_feature_matrix
from api.ml import ConstantProbability
from api.schema import LABELS

DATA_DIR = ROOT / "data" / "raw"
MODEL_OUT = ROOT / "models" / "image_baseline.joblib"
SUBMISSION_OUT = ROOT / "data" / "processed" / "image_submission.csv"
CACHE_DIR = ROOT / "data" / "processed" / "feature_cache"
PRIOR_BLEND = 0.35
CLIP_RANGE = (0.02, 0.98)


def main() -> None:
    args = parse_args()
    config = FeatureConfig(image_size=args.image_size, slices_per_series=args.slices_per_series)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    train_path = Path(args.labels_csv) if args.labels_csv else DATA_DIR / "train.csv"
    train = pd.read_csv(train_path)
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    labeled = train.dropna(subset=LABELS, how="any").copy()
    if labeled.empty:
        raise SystemExit("No labeled training rows found in train.csv.")

    labeled[LABELS] = labeled[LABELS].fillna(0).astype(int)
    if args.max_studies:
        labeled = labeled.head(args.max_studies).copy()
    study_uids = labeled["StudyInstanceUID"].astype(str).tolist()
    x = load_or_build_features("train", study_uids, train_series, config, args.rebuild_cache)
    y = labeled[LABELS].to_numpy(dtype=np.int8)

    if len(labeled) < 10:
        raise SystemExit("Need at least 10 labeled studies for a validation split.")

    indices = np.arange(len(labeled))
    train_idx, valid_idx = train_test_split(indices, test_size=args.valid_size, random_state=args.seed)
    models = fit_label_models(x[train_idx], y[train_idx])
    valid_priors = label_priors(y[train_idx])
    valid_pred = predict_matrix(models, x[valid_idx], valid_priors)
    print_metrics(y[valid_idx], valid_pred)

    final_models = fit_label_models(x, y)
    final_priors = label_priors(y)
    artifact = {
        "model_type": "dicom_image_baseline",
        "models": final_models,
        "priors": final_priors,
        "prior_blend": PRIOR_BLEND,
        "clip_range": CLIP_RANGE,
        "labels": LABELS,
        "feature_config": config,
        "training_studies": len(labeled),
        "labels_csv": str(train_path),
        "notes": [
            "DICOM image baseline using sampled slices by anatomical plane.",
            "Replace feature extraction with CNN embeddings for a stronger leaderboard model.",
        ],
    }
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_OUT)
    print(f"saved model: {MODEL_OUT}")

    if args.submission:
        write_submission(artifact, config, args.rebuild_cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--slices-per-series", type=int, default=5)
    parser.add_argument("--valid-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--labels-csv", default="")
    parser.add_argument("--max-studies", type=int, default=0)
    parser.add_argument("--submission", action="store_true", help="Also write a test submission CSV.")
    return parser.parse_args()


def load_or_build_features(
    split: str,
    study_uids: list[str],
    series: pd.DataFrame,
    config: FeatureConfig,
    rebuild: bool,
) -> np.ndarray:
    cache_path = CACHE_DIR / f"{split}_i{config.image_size}_s{config.slices_per_series}_{len(study_uids)}.npz"
    if cache_path.exists() and not rebuild:
        payload = np.load(cache_path, allow_pickle=False)
        cached_uids = payload["study_uids"].astype(str).tolist()
        if cached_uids == study_uids:
            return payload["features"].astype(np.float32)

    print(f"extracting {split} image features for {len(study_uids)} studies...")
    features = build_feature_matrix(DATA_DIR, split, study_uids, series, config)
    np.savez_compressed(cache_path, study_uids=np.asarray(study_uids), features=features)
    return features


def fit_label_models(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    models: dict[str, object] = {}
    for index, label in enumerate(LABELS):
        target = y[:, index]
        if len(np.unique(target)) < 2:
            models[label] = ConstantProbability(float(target.mean()))
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="liblinear",
                C=0.25,
                random_state=13,
            ),
        )
        model.fit(x, target)
        models[label] = model
    return models


def label_priors(y: np.ndarray) -> dict[str, float]:
    return {
        label: float(np.clip(y[:, index].mean(), 0.001, 0.999))
        for index, label in enumerate(LABELS)
    }


def predict_matrix(models: dict[str, object], x: np.ndarray, priors: dict[str, float]) -> np.ndarray:
    columns = []
    for label in LABELS:
        proba = models[label].predict_proba(x)[:, 1]
        proba = (1.0 - PRIOR_BLEND) * proba + PRIOR_BLEND * priors[label]
        columns.append(np.clip(proba, CLIP_RANGE[0], CLIP_RANGE[1]))
    return np.column_stack(columns)


def print_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    losses = []
    aucs = []
    print("validation metrics")
    for index, label in enumerate(LABELS):
        truth = y_true[:, index]
        pred = y_pred[:, index]
        loss = log_loss(truth, pred, labels=[0, 1])
        losses.append(loss)
        auc_text = "n/a"
        if len(np.unique(truth)) == 2:
            auc = roc_auc_score(truth, pred)
            aucs.append(auc)
            auc_text = f"{auc:.4f}"
        print(f"  {label:17s} log_loss={loss:.4f} auc={auc_text}")
    print(f"  mean_log_loss     {float(np.mean(losses)):.4f}")
    if aucs:
        print(f"  mean_auc          {float(np.mean(aucs)):.4f}")


def write_submission(artifact: dict, config: FeatureConfig, rebuild_cache: bool) -> None:
    test = pd.read_csv(DATA_DIR / "test.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")
    study_uids = test["StudyInstanceUID"].astype(str).tolist()
    x_test = load_or_build_features("test", study_uids, test_series, config, rebuild_cache)
    predictions = predict_matrix(artifact["models"], x_test, artifact["priors"])

    frame = pd.DataFrame(predictions, columns=LABELS)
    frame.insert(0, "StudyInstanceUID", study_uids)
    SUBMISSION_OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SUBMISSION_OUT, index=False)
    print(f"saved submission: {SUBMISSION_OUT}")


if __name__ == "__main__":
    main()
