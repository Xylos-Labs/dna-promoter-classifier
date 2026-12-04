"""Tests for the small LightGBM hyperparameter grid search (Day 7).

Uses a small numeric synthetic set (the label is a threshold on the first
two features), so the search runs in well under a second and needs no DNA
featurisation: the search only ever sees arrays and a validation split.
"""

import numpy as np
import pytest

from dna_promoter.models import (
    LIGHTGBM_DEFAULT_PARAMS,
    LIGHTGBM_GRID,
    grid_search_lightgbm,
    make_lightgbm,
)

_SMALL_GRID = [
    {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 20},
    {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 20},
    {"num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 40},
]


def _numeric(n: int = 200, n_feat: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_feat))
    y = ((X[:, 0] + X[:, 1]) > 0).astype(int)
    return X[:150], y[:150], X[150:], y[150:]


def test_grid_search_evaluates_every_config_and_picks_best_on_val():
    X_train, y_train, X_val, y_val = _numeric()
    result = grid_search_lightgbm(X_train, y_train, X_val, y_val, grid=_SMALL_GRID)
    assert result is not None
    assert len(result["results"]) == len(_SMALL_GRID)
    assert [r["params"] for r in result["results"]] == _SMALL_GRID
    best_val = max(
        r["validation"]["roc_auc"] for r in result["results"]
    )
    assert result["best"]["validation"]["roc_auc"] == best_val
    assert result["best"]["params"] in _SMALL_GRID
    assert result["best"]["validation"]["roc_auc"] > 0.9


def test_grid_search_is_deterministic_for_a_fixed_seed():
    X_train, y_train, X_val, y_val = _numeric()
    first = grid_search_lightgbm(X_train, y_train, X_val, y_val, grid=_SMALL_GRID)
    second = grid_search_lightgbm(X_train, y_train, X_val, y_val, grid=_SMALL_GRID)
    assert first == second


def test_grid_search_rejects_an_empty_grid():
    X_train, y_train, X_val, y_val = _numeric()
    with pytest.raises(ValueError, match="grid must contain at least one config"):
        grid_search_lightgbm(X_train, y_train, X_val, y_val, grid=[])


def test_default_grid_contains_the_shipped_baseline():
    assert len(LIGHTGBM_GRID) == 12
    assert len({tuple(sorted(c.items())) for c in LIGHTGBM_GRID}) == 12
    baseline = {
        "num_leaves": LIGHTGBM_DEFAULT_PARAMS["num_leaves"],
        "learning_rate": LIGHTGBM_DEFAULT_PARAMS["learning_rate"],
        "min_child_samples": LIGHTGBM_DEFAULT_PARAMS["min_child_samples"],
    }
    assert baseline in LIGHTGBM_GRID


def test_make_lightgbm_uses_baseline_defaults():
    model = make_lightgbm()
    params = model.get_params()
    assert params["n_estimators"] == 300
    assert params["learning_rate"] == 0.05
    assert params["num_leaves"] == 31
    assert params["min_child_samples"] == 20
    tuned = make_lightgbm({"num_leaves": 63, "learning_rate": 0.03})
    tuned_params = tuned.get_params()
    assert tuned_params["num_leaves"] == 63
    assert tuned_params["learning_rate"] == 0.03
    assert tuned_params["n_estimators"] == 300
