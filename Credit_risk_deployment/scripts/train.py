"""Regenerate the portable research model and aggregate results, with no SQL dependency.
Usage: python -m scripts.train /path/to/UCI_Credit_Card.csv [--bundle path/to/model_bundle]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from api.model import CATS, FIELDS, ROOT, Predictor, encode, features


def fit(train, valid, cal, x, y):
    scaler = StandardScaler().fit(features(x[train]))
    spec = dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        cats=[
            sorted(np.unique(x[train, i]).astype(int).tolist(), key=str) for i in CATS
        ],
    )
    encoded = torch.tensor(encode(x, spec), dtype=torch.float32)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Linear(encoded.shape[1], 64),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=1e-4)
    labels = torch.tensor(y[train], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - labels).sum() / labels.sum())
    batches = DataLoader(
        TensorDataset(encoded[train], labels),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    best, wait = -1, 0
    for epoch in range(50):
        net.train()
        for batch, target in batches:
            opt.zero_grad()
            loss_fn(net(batch).flatten(), target).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        net.eval()
        with torch.no_grad():
            ap = average_precision_score(
                y[valid], net(encoded[valid]).flatten().numpy()
            )
        if ap > best + 1e-5:
            best, wait, state = ap, 0, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait >= 8:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        logits = net(encoded[cal]).numpy().clip(-16.11809555, 16.11809555)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logits, y[cal])
    spec["calibration"] = [float(lr.coef_[0, 0]), float(lr.intercept_[0])]
    spec["layers"] = [
        [m.weight.tolist(), m.bias.tolist()] for m in net if isinstance(m, nn.Linear)
    ]
    with torch.no_grad():
        expected = lr.predict_proba(
            net(encoded[valid]).numpy().clip(-16.11809555, 16.11809555)
        )[:, 1]
    assert np.allclose(Predictor(spec).predict(x[valid]), expected, atol=2e-6)
    p = Predictor(spec).predict(x[valid])
    spec["threshold"] = max(
        range(1, 100), key=lambda i: f1_score(y[valid], p >= i / 100)
    )
    spec["source"] = "CPU refit"
    print("Validation AP", best)
    return spec


def convert(folder):
    # Only use a trusted, locally exported folder. joblib and Python modules can execute code.
    sys.path.insert(0, str(folder.resolve()))
    from lending_runtime import LendingPredictor

    model = LendingPredictor(folder)
    assert (
        model.metadata["architecture"] == "MLP"
        and model.metadata["raw_columns"] == FIELDS
    )
    pre, lr = model.preprocessor, model.calibrator.model
    spec = dict(
        source="Colab export",
        mean=pre.numeric_scaler.mean_.tolist(),
        scale=pre.numeric_scaler.scale_.tolist(),
        cats=[[int(v) for v in c] for c in pre.onehot.categories_],
        calibration=[float(lr.coef_[0, 0]), float(lr.intercept_[0])],
        threshold=round(100 * model.metadata["threshold"]),
        layers=[
            [m.weight.tolist(), m.bias.tolist()]
            for m in model.model.network
            if isinstance(m, nn.Linear)
        ],
    )
    inp = pd.read_csv(folder / "example_input.csv")[FIELDS]
    assert np.allclose(
        Predictor(spec).predict(inp.values), model.predict_proba(inp)[:, 1], atol=1e-5
    )
    return spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv).sort_values("ID")
    frame["EDUCATION"] = frame.EDUCATION.replace({0: 4, 5: 4, 6: 4})
    frame["MARRIAGE"] = frame.MARRIAGE.replace({0: 3})
    y = frame.iloc[:, -1].to_numpy(dtype=int)
    x = frame[FIELDS].to_numpy(dtype=float)
    assert len(x) == 30000 and y.sum() == 6636 and np.isfinite(x).all()

    def split(ids, size):
        return train_test_split(ids, test_size=size, random_state=42, stratify=y[ids])

    development, test = split(np.arange(len(x)), 0.2)
    train, other = split(development, 0.25)
    valid, cal = split(other, 0.5)
    spec = convert(args.bundle) if args.bundle else fit(train, valid, cal, x, y)
    model = Predictor(spec)
    p, t = model.predict(x[test]), y[test]
    print(
        spec["source"],
        spec["threshold"],
        roc_auc_score(t, p),
        average_precision_score(t, p),
    )

    def policy(i):
        flags = p >= i / 100
        return [int(flags.sum()), int(t[flags].sum())]

    def curve(a, b):
        return np.round(
            np.stack([a, b], 1)[np.linspace(0, len(a) - 1, 121).astype(int)], 5
        ).tolist()

    a, b, _ = roc_curve(t, p)
    precision, recall, _ = precision_recall_curve(t, p)

    def hist(mask):
        return np.histogram(p[mask], np.linspace(0, 1, 11))[0].tolist()

    stats = dict(
        auc=roc_auc_score(t, p),
        ap=average_precision_score(t, p),
        brier=brier_score_loss(t, p),
        roc=curve(a, b),
        pr=curve(recall, precision),
        policies=[policy(i) for i in range(101)],
        histogram=[hist(t == 0), hist(t == 1)],
    )
    # Construct illustrative profiles. Shuffle demographics independently and round NT$ histories.
    rng = np.random.default_rng(123)

    def synthetic(ids):
        rows = x[ids].copy()
        for i in [1, 2, 3, 4]:
            rng.shuffle(rows[:, i])
        rows[:, 11:] = np.round(rows[:, 11:], -2)
        return rows.astype(int)

    pool = synthetic(rng.choice(test, 800, replace=False))
    probs = model.predict(pool)
    examples = [
        pool[np.argmin(abs(probs - target))].tolist()
        for target in [0.406, 0.094, 0.73, 0.17, 0.32, 0.54, 0.07, 0.25]
    ]
    background = synthetic(rng.choice(train, 32, replace=False)).tolist()
    for name, data in [
        ("weights", spec),
        (
            "research",
            dict(
                **stats,
                examples=examples,
                background=background,
                fields=FIELDS,
                expected=model.predict(examples).tolist(),
            ),
        ),
    ]:
        (ROOT / "src" / f"{name}.json").write_text(
            json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
        )
    print(
        "Examples", model.predict(examples), "Review counts", policy(spec["threshold"])
    )


if __name__ == "__main__":
    main()
