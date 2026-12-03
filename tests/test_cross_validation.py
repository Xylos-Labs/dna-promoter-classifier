"""Tests for stratified k-fold cross-validation reporting.

Uses the same easy synthetic set as the smoke test: promoters carry the
canonical -35 (TTGACA) and -10 (TATAAT) hexamers, non-promoters are random
ACGT. A logistic regression should separate these easily, so the CV means
should be high and the folds should agree with each other.
"""

import random

import numpy as np
import pytest

from dna_promoter import features as feat
from dna_promoter.models import cross_validate, get_models


def _synthetic(n_pos: int = 50, n_neg: int = 50, seed: int = 0):
    rng = random.Random(seed)
    bases = "ACGT"
    pos = []
    for _ in range(n_pos):
        seq = [rng.choice(bases) for _ in range(81)]
        seq[20:26] = list("TTGACA")
        seq[55:61] = list("TATAAT")
        pos.append("".join(seq))
    neg = ["".join(rng.choice(bases) for _ in range(81)) for _ in range(n_neg)]
    X = feat.featurize_many(pos + neg)
    y = np.array([1] * n_pos + [0] * n_neg)
    return X, y


def test_cross_validate_logreg_reports_mean_and_std():
    X, y = _synthetic()
    results = cross_validate({"logreg": get_models()["logreg"]}, X, y)
    assert set(results) == {"logreg"}
    cv = results["logreg"]
    assert cv["n_splits"] == 5
    assert cv["n"] == 100
    for metric in ("accuracy", "roc_auc", "mcc"):
        assert 0.0 <= cv[f"{metric}_mean"] <= 1.0
        assert cv[f"{metric}_std"] >= 0.0
    # The synthetic promoters are easy: CV should be near-perfect and the
    # folds should agree closely.
    assert cv["roc_auc_mean"] > 0.9
    assert cv["roc_auc_std"] < 0.1


def test_cross_validate_is_deterministic_for_a_fixed_seed():
    X, y = _synthetic()
    models = {"logreg": get_models()["logreg"]}
    first = cross_validate(models, X, y, seed=42)
    second = cross_validate(models, X, y, seed=42)
    assert first == second


def test_cross_validate_accepts_other_fold_counts():
    X, y = _synthetic()
    results = cross_validate(
        {"logreg": get_models()["logreg"]}, X, y, n_splits=2
    )
    assert results["logreg"]["n_splits"] == 2


def test_cross_validate_rejects_fewer_than_two_folds():
    X, y = _synthetic()
    with pytest.raises(ValueError, match="n_splits must be at least 2"):
        cross_validate({"logreg": get_models()["logreg"]}, X, y, n_splits=1)
