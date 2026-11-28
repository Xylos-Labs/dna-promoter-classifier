"""Smoke test: the full train/predict path works on a tiny synthetic set.

Synthetic promoters carry the canonical -35 (TTGACA) and -10 (TATAAT)
hexamers; synthetic non-promoters are random ACGT. A logistic regression
should separate these easily, which exercises featurisation, fitting and
probability output without touching the real dataset.
"""

import random

import joblib
import numpy as np

from dna_promoter import features as feat
from dna_promoter.models import get_models


def _synthetic(n_pos: int = 40, n_neg: int = 40, seed: int = 0):
    rng = random.Random(seed)
    bases = "ACGT"
    pos = []
    for _ in range(n_pos):
        # 81 bp: random background with TTGACA at ~-35 and TATAAT at ~-10.
        seq = [rng.choice(bases) for _ in range(81)]
        seq[20:26] = list("TTGACA")
        seq[55:61] = list("TATAAT")
        pos.append("".join(seq))
    neg = ["".join(rng.choice(bases) for _ in range(81)) for _ in range(n_neg)]
    X = feat.featurize_many(pos + neg)
    y = np.array([1] * n_pos + [0] * n_neg)
    return X, y


def test_smoke_train_logreg_on_synthetic():
    X, y = _synthetic()
    model = get_models()["logreg"]
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (80,)
    assert ((proba[:40] > 0.5).mean()) >= 0.9  # promoters score high
    assert ((proba[40:] < 0.5).mean()) >= 0.9  # non-promoters score low


def _realistic_promoter(seed: int = 123) -> str:
    """One 81 bp promoter: random background, motifs at the training positions."""
    rng = random.Random(seed)
    seq = [rng.choice("ACGT") for _ in range(81)]
    seq[20:26] = list("TTGACA")
    seq[55:61] = list("TATAAT")
    return "".join(seq)


def test_model_artifact_roundtrip(tmp_path):
    X, y = _synthetic()
    model = get_models()["logreg"]
    model.fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "model_name": "logreg",
                 "ks": feat.DEFAULT_KS, "feature_dim": feat.feature_dim()}, path)
    artifact = joblib.load(path)
    X1 = feat.featurize(_realistic_promoter(), tuple(artifact["ks"])).reshape(1, -1)
    assert float(artifact["model"].predict_proba(X1)[0, 1]) > 0.5
