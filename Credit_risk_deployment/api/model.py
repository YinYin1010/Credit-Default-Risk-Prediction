"""Portable forward pass for the notebook's weighted, sigmoid-calibrated MLP."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    *[f"BILL_AMT{i}" for i in range(1, 7)],
    *[f"PAY_AMT{i}" for i in range(1, 7)],
]
CATS = [1, 2, 3, 5, 6, 7, 8, 9, 10]


def features(x):
    limit = x[:, 0]
    bills, paid = x[:, 11:17][:, ::-1], x[:, 17:23][:, ::-1]
    due = np.maximum(bills, 0)
    delays = np.maximum(x[:, 5:11][:, ::-1], 0)

    def slope(a):
        return a @ (np.arange(6) - 2.5) / 17.5

    raw = np.column_stack(
        [
            limit,
            x[:, 4],
            x[:, 11:],
            (delays > 0).sum(1),
            (delays >= 2).sum(1),
            delays.max(1),
            delays.mean(1),
            slope(delays),
            bills.mean(1),
            bills.std(1),
            slope(bills),
            paid.mean(1),
            paid.std(1),
            slope(paid),
            due[:, -1] / limit,
            due.mean(1) / limit,
            paid.sum(1) / (due.sum(1) + 1),
            limit - due[:, -1],
            bills[:, -1] - bills[:, -2],
            paid[:, -1] - paid[:, -2],
            (paid == 0).sum(1),
        ]
    )
    return np.sign(raw) * np.log1p(np.abs(raw))


def encode(x, spec):
    nums = (features(x) - spec["mean"]) / spec["scale"]
    return np.column_stack(
        [nums, *[x[:, [i]] == cats for i, cats in zip(CATS, spec["cats"])]]
    )


class Predictor:
    def __init__(self, spec=None):
        self.spec = spec or json.loads((ROOT / "src" / "weights.json").read_text())
        self.layers = [(np.asarray(w).T, np.asarray(b)) for w, b in self.spec["layers"]]

    def predict(self, rows):
        h = encode(np.asarray(rows, dtype=float), self.spec)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(0, h)
        coef, intercept = self.spec["calibration"]
        z = np.clip(h[:, 0], -16.11809555, 16.11809555)
        return 1 / (1 + np.exp(-(coef * z + intercept)))
