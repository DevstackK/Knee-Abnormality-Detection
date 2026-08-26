from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.deep_features import DeepFeatureConfig, TimmSliceEncoder, build_deep_feature_matrix
from api.ml import ConstantProbability
from api.schema import LABELS

DATA_DIR = ROOT / "data" / "raw"
MODEL_OUT = ROOT / "models" / "cnn_embedding_baseline.joblib"
SUBMISSION_OUT = ROOT / "data" / "processed" / "cnn_submission.csv"
CACHE_DIR = ROOT / "data" / "processed" / "feature_cache"
PRIOR_BLEND = 0.30
CLIP_RANGE = (0.02, 0.98)


def main() -> None:
    args = parse_args()
    config = DeepFeatureConfig(
        model_name=args.model_name,
        image_size=args.image_size,
        slices_per_series=args.slices_per_series,
        batch_size=args.batch_size,
    )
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

    device = resolve_device(args.device)
    print(f"using device: {device}", flush=True)
    encoder = TimmSliceEncoder(config.model_name, device=device, pretrained=not args.no_pretrained)
    if args.gold_validation and "label_source" in labeled.columns:
        train_rows = labeled[labeled["label_source"] != "gold"].copy()
        valid_rows = labeled[labeled["label_source"] == "gold"].copy()
        if train_rows.empty or valid_rows.empty:
            raise SystemExit("--gold-validation requires both weak_report and gold rows.")
        x_train = load_or_build_features(
            "train",
            train_rows["StudyInstanceUID"].astype(str).tolist(),
            train_series,
            encoder,
            config,
            args.rebuild_cache,
            args.progress_every,
        )
        y_train = train_rows[LABELS].to_numpy(dtype=np.int8)
        x_valid = load_or_build_features(
            "train",
            valid_rows["StudyInstanceUID"].astype(str).tolist(),
            train_series,
            encoder,
            config,
            args.rebuild_cache,
            args.progress_every,
        )
        y_valid = valid_rows[LABELS].to_numpy(dtype=np.int8)
        models = fit_label_models(x_train, y_train, args.classifier)
        valid_priors = label_priors(y_train)
        valid_pred = predict_matrix(models, x_valid, valid_priors)
        print("gold holdout validation")
        print_metrics(y_valid, valid_pred)
        final_uids = [
            *train_rows["StudyInstanceUID"].astype(str).tolist(),
            *valid_rows["StudyInstanceUID"].astype(str).tolist(),
        ]
        x_final = np.vstack([x_train, x_valid])
        y_final = np.vstack([y_train, y_valid])
    else:
        study_uids = labeled["StudyInstanceUID"].astype(str).tolist()
        x = load_or_build_features(
            "train",
            study_uids,
            train_series,
            encoder,
            config,
            args.rebuild_cache,
            args.progress_every,
        )
        y = labeled[LABELS].to_numpy(dtype=np.int8)
        train_idx, valid_idx = train_test_split(
            np.arange(len(labeled)),
            test_size=args.valid_size,
            random_state=args.seed,
        )
        models = fit_label_models(x[train_idx], y[train_idx], args.classifier)
        valid_priors = label_priors(y[train_idx])
        valid_pred = predict_matrix(models, x[valid_idx], valid_priors)
        print_metrics(y[valid_idx], valid_pred)
        final_uids = study_uids
        x_final = x
        y_final = y
    final_models = fit_label_models(x_final, y_final, args.classifier)
    final_priors = label_priors(y_final)
    artifact = {
        "model_type": "dicom_cnn_embedding_baseline",
        "models": final_models,
        "priors": final_priors,
        "prior_blend": PRIOR_BLEND,
        "clip_range": CLIP_RANGE,
        "labels": LABELS,
        "feature_config": config,
        "encoder_num_features": encoder.num_features,
        "training_studies": len(labeled),
        "labels_csv": str(train_path),
        "classifier": args.classifier,
        "notes": [
            f"Pretrained timm encoder: {config.model_name}.",
            "Study features aggregate sampled slice embeddings by anatomical plane.",
        ],
    }
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_OUT)
    print(f"saved model: {MODEL_OUT}")

    if args.submission:
        write_submission(artifact, encoder, config, args.rebuild_cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="efficientnet_b0.ra_in1k")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--slices-per-series", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--valid-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--classifier", choices=["logistic", "extratrees"], default="logistic")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--labels-csv", default="")
    parser.add_argument("--max-studies", type=int, default=0)
    parser.add_argument("--gold-validation", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--submission", action="store_true")
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested, but torch.cuda.is_available() is false.")
    return device


def load_or_build_features(
    split: str,
    study_uids: list[str],
    series: pd.DataFrame,
    encoder: TimmSliceEncoder,
    config: DeepFeatureConfig,
    rebuild: bool,
    progress_every: int,
) -> np.ndarray:
    safe_name = config.model_name.replace("/", "_").replace(".", "_")
    cache_path = CACHE_DIR / (
        f"{split}_{safe_name}_i{config.image_size}_s{config.slices_per_series}_{len(study_uids)}.npz"
    )
    if cache_path.exists() and not rebuild:
        payload = np.load(cache_path, allow_pickle=False)
        cached_uids = payload["study_uids"].astype(str).tolist()
        if cached_uids == study_uids:
            return payload["features"].astype(np.float32)

    print(f"extracting {split} CNN embeddings for {len(study_uids)} studies...", flush=True)
    features = build_deep_feature_matrix(
        DATA_DIR,
        split,
        study_uids,
        series,
        encoder,
        config,
        progress_every=progress_every,
    )
    np.savez_compressed(cache_path, study_uids=np.asarray(study_uids), features=features)
    return features


def fit_label_models(x: np.ndarray, y: np.ndarray, classifier: str) -> dict[str, object]:
    models: dict[str, object] = {}
    for index, label in enumerate(LABELS):
        target = y[:, index]
        if len(np.unique(target)) < 2:
            models[label] = ConstantProbability(float(target.mean()))
            continue
        if classifier == "extratrees":
            model = ExtraTreesClassifier(
                n_estimators=400,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=17 + index,
                n_jobs=-1,
            )
        else:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                    C=0.1,
                    random_state=17 + index,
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


def write_submission(artifact: dict, encoder: TimmSliceEncoder, config: DeepFeatureConfig, rebuild_cache: bool) -> None:
    test = pd.read_csv(DATA_DIR / "test.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")
    study_uids = test["StudyInstanceUID"].astype(str).tolist()
    x_test = load_or_build_features("test", study_uids, test_series, encoder, config, rebuild_cache, 1)
    predictions = predict_matrix(artifact["models"], x_test, artifact["priors"])

    frame = pd.DataFrame(predictions, columns=LABELS)
    frame.insert(0, "StudyInstanceUID", study_uids)
    SUBMISSION_OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SUBMISSION_OUT, index=False)
    print(f"saved submission: {SUBMISSION_OUT}")


if __name__ == "__main__":
    main()
