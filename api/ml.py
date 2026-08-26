from __future__ import annotations

import numpy as np


class ConstantProbability:
    def __init__(self, probability: float):
        self.probability = float(np.clip(probability, 0.001, 0.999))

    def predict_proba(self, x):
        n = len(x)
        p1 = np.full(n, self.probability, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])
