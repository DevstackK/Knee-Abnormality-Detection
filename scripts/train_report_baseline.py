from __future__ import annotations

from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.schema import LABELS

DATA = ROOT / "data" / "raw" / "train.csv"
OUT = ROOT / "models" / "report_baseline.joblib"


def main() -> None:
    train = pd.read_csv(DATA)
    train["Report"] = train["Report"].fillna("")
    # Kaggle training labels may contain blanks for non-applicable targets.
    # The baseline is a deployment smoke test, so blanks are treated as negative.
    y = train[LABELS].fillna(0).astype(int)
    model = make_pipeline(
        TfidfVectorizer(min_df=2, max_features=60000, ngram_range=(1, 2), strip_accents="unicode"),
        OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")),
    )
    model.fit(train["Report"], y)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
