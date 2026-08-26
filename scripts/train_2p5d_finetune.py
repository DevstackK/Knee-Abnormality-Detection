from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import sys

import joblib
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.image_features import PLANES, ordered_dicom_paths, read_dicom_image
from api.schema import LABELS

DATA_DIR = ROOT / "data" / "raw"
MODEL_OUT = ROOT / "models" / "finetuned_2p5d.pt"
SUBMISSION_OUT = ROOT / "data" / "processed" / "finetuned_2p5d_submission.csv"


@dataclass(frozen=True)
class TrainConfig:
    model_name: str
    image_size: int
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    seed: int
    labels_csv: str
    gold_validation: bool


class KneeStudyDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, series: pd.DataFrame, split: str, image_size: int, train: bool):
        self.rows = rows.reset_index(drop=True)
        self.series = series
        self.split = split
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        study_uid = str(row["StudyInstanceUID"])
        image = self._study_tensor(study_uid)
        if self.train and random.random() < 0.5:
            image = torch.flip(image, dims=[2])
        if all(label in row and pd.notna(row[label]) for label in LABELS):
            target = torch.tensor(row[LABELS].astype(float).to_numpy(), dtype=torch.float32)
        else:
            target = torch.zeros(len(LABELS), dtype=torch.float32)
        return image, target, study_uid

    def _study_tensor(self, study_uid: str) -> torch.Tensor:
        channels = []
        rows = self.series[self.series["StudyInstanceUID"] == study_uid]
        for plane in PLANES:
            plane_rows = rows[rows["Anatomical_Plane"] == plane]
            image = None
            for _, series_row in plane_rows.iterrows():
                folder = DATA_DIR / f"{self.split}_series" / study_uid / str(series_row["SeriesInstanceUID"])
                paths = ordered_dicom_paths(folder)
                if paths:
                    image = read_dicom_image(paths[len(paths) // 2], self.image_size)
                    if image is not None:
                        break
            if image is None:
                image = np.zeros((self.image_size, self.image_size), dtype=np.float32)
            channels.append(torch.from_numpy(image).float())
        return torch.stack(channels, dim=0)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"using device: {device}", flush=True)

    train_path = Path(args.labels_csv) if args.labels_csv else DATA_DIR / "train.csv"
    train = pd.read_csv(train_path)
    series = pd.read_csv(DATA_DIR / "train_series.csv")
    labeled = train.dropna(subset=LABELS, how="any").copy()
    labeled[LABELS] = labeled[LABELS].fillna(0).astype(float)
    if args.max_studies:
        labeled = labeled.head(args.max_studies).copy()

    if args.gold_validation and "label_source" in labeled.columns:
        train_rows = labeled[labeled["label_source"] != "gold"].copy()
        valid_rows = labeled[labeled["label_source"] == "gold"].copy()
        if train_rows.empty or valid_rows.empty:
            raise SystemExit("--gold-validation requires weak_report and gold rows.")
    else:
        valid_rows = labeled.sample(frac=args.valid_size, random_state=args.seed)
        train_rows = labeled.drop(index=valid_rows.index)

    train_loader = DataLoader(
        KneeStudyDataset(train_rows, series, "train", args.image_size, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    valid_loader = DataLoader(
        KneeStudyDataset(valid_rows, series, "train", args.image_size, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    model = timm.create_model(args.model_name, pretrained=not args.no_pretrained, in_chans=3, num_classes=len(LABELS))
    model.to(device)
    pos_weight = positive_weights(train_rows[LABELS].to_numpy(dtype=np.float32)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    best_loss = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        y_true, y_pred = predict(model, valid_loader, device)
        metrics = metrics_for(y_true, y_pred)
        print(
            f"epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} "
            f"valid_log_loss={metrics['mean_log_loss']:.4f} valid_auc={metrics['mean_auc']:.4f}",
            flush=True,
        )
        if metrics["mean_log_loss"] < best_loss:
            best_loss = metrics["mean_log_loss"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    save_checkpoint(model, args, train_path, len(train_rows), len(valid_rows), best_loss)

    if args.submission:
        write_submission(model, args, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="efficientnet_b0.ra_in1k")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--labels-csv", default="")
    parser.add_argument("--max-studies", type=int, default=0)
    parser.add_argument("--gold-validation", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--submission", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested, but torch.cuda.is_available() is false.")
    return device


def positive_weights(y: np.ndarray) -> torch.Tensor:
    positives = y.sum(axis=0)
    negatives = len(y) - positives
    weights = negatives / np.maximum(positives, 1)
    return torch.tensor(np.clip(weights, 1.0, 20.0), dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device: str) -> float:
    model.train()
    total = 0.0
    count = 0
    for images, targets, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach().cpu()) * len(images)
        count += len(images)
    return total / max(count, 1)


@torch.inference_mode()
def predict(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets = []
    predictions = []
    for images, y, _ in loader:
        logits = model(images.to(device))
        proba = torch.sigmoid(logits).detach().cpu().numpy()
        targets.append(y.numpy())
        predictions.append(np.clip(proba, 0.02, 0.98))
    return np.vstack(targets), np.vstack(predictions)


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    losses = []
    aucs = []
    for index in range(len(LABELS)):
        truth = y_true[:, index]
        pred = y_pred[:, index]
        losses.append(log_loss(truth, pred, labels=[0, 1]))
        if len(np.unique(truth)) == 2:
            aucs.append(roc_auc_score(truth, pred))
    return {
        "mean_log_loss": float(np.mean(losses)),
        "mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
    }


def save_checkpoint(model, args, labels_csv: Path, train_count: int, valid_count: int, best_loss: float) -> None:
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    config = TrainConfig(
        model_name=args.model_name,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        labels_csv=str(labels_csv),
        gold_validation=args.gold_validation,
    )
    torch.save(
        {
            "model_type": "finetuned_2p5d",
            "state_dict": model.state_dict(),
            "labels": LABELS,
            "config": asdict(config),
            "train_count": train_count,
            "valid_count": valid_count,
            "best_valid_log_loss": best_loss,
        },
        MODEL_OUT,
    )
    print(f"saved model: {MODEL_OUT}", flush=True)


def write_submission(model, args, device: str) -> None:
    test = pd.read_csv(DATA_DIR / "test.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")
    loader = DataLoader(
        KneeStudyDataset(test, test_series, "test", args.image_size, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )
    _, predictions = predict(model, loader, device)
    frame = pd.DataFrame(predictions, columns=LABELS)
    frame.insert(0, "StudyInstanceUID", test["StudyInstanceUID"].astype(str).tolist())
    SUBMISSION_OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SUBMISSION_OUT, index=False)
    print(f"saved submission: {SUBMISSION_OUT}", flush=True)


if __name__ == "__main__":
    main()
