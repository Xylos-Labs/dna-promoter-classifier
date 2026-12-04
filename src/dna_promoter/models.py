"""Model definitions and evaluation metrics.

Models (all CPU-only):
  - logreg:      Logistic Regression on standardised features.
  - random_forest: Random Forest, 300 trees.
  - xgboost:     XGBoost gradient boosting, 300 rounds (if xgboost installed).
  - lightgbm:    LightGBM gradient boosting, 300 rounds (if lightgbm installed).

Model selection uses the validation set only; the held-out test set is
evaluated once, for the selected model and for every model (reported).
"""

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_lightgbm(params: dict[str, Any] | None = None, random_state: int = 42) -> Any:
    """Build an LGBMClassifier from ``params`` (defaults = shipped baseline).

    Raises ImportError when lightgbm is not installed.
    """
    from lightgbm import LGBMClassifier

    merged = dict(LIGHTGBM_DEFAULT_PARAMS)
    if params:
        merged.update(params)
    return LGBMClassifier(
        n_jobs=2, verbose=-1, random_state=random_state, **merged
    )


# Default LightGBM hyperparameters (the baseline shipped since v0.1.0) and
# the small grid searched on Day 7. The grid always contains the baseline
# config, so the search can only match or beat it on the validation set.
LIGHTGBM_DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
}

LIGHTGBM_GRID: list[dict[str, Any]] = [
    {"num_leaves": leaves, "learning_rate": lr, "min_child_samples": mcs}
    for leaves in (15, 31, 63)
    for lr in (0.03, 0.05)
    for mcs in (20, 40)
]


def grid_search_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    grid: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Small grid search over LightGBM hyperparameters.

    Each config is fitted on the training split and scored on the
    validation split only (ROC-AUC, MCC tie-break); the test set is never
    touched here. Returns ``{"results": [...], "best": {...}}`` where each
    result is ``{"params": {...}, "validation": {...}}``, or ``None`` when
    lightgbm is not installed.
    """
    if grid is None:
        grid = LIGHTGBM_GRID
    if not grid:
        raise ValueError("grid must contain at least one config")
    try:
        results = []
        for params in grid:
            model = make_lightgbm(params, random_state=seed)
            model.fit(X_train, y_train)
            results.append(
                {"params": dict(params), "validation": evaluate(model, X_val, y_val)}
            )
    except ImportError:
        return None
    best = max(
        results,
        key=lambda r: (r["validation"]["roc_auc"], r["validation"]["mcc"]),
    )
    return {"results": results, "best": best}


def get_models(random_state: int = 42) -> dict[str, Any]:
    """Return {name: unfitted sklearn-compatible estimator}."""
    models = {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, C=1.0, random_state=random_state
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            n_jobs=2,
            random_state=random_state,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            n_jobs=2,
            random_state=random_state,
        )
    except ImportError:
        pass
    try:
        models["lightgbm"] = make_lightgbm(random_state=random_state)
    except ImportError:
        pass
    return models


def cross_validate(
    models: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Stratified k-fold cross-validation for each model.

    Each fold fits a fresh clone on the training folds and evaluates it
    with :func:`evaluate` on the held-out fold. Returns, per model, the
    mean and standard deviation (population std, ddof=0) of accuracy,
    ROC-AUC and MCC across folds, plus ``n_splits`` and ``n``.

    Callers must pass data that excludes any held-out evaluation set:
    cross-validation is a property of the training data, not of the test
    set, so it is reported alongside the held-out numbers, never instead
    of them.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        fold_metrics = []
        for train_idx, val_idx in cv.split(X, y):
            fold_model = clone(model)
            fold_model.fit(X[train_idx], y[train_idx])
            fold_metrics.append(evaluate(fold_model, X[val_idx], y[val_idx]))
        results[name] = {
            "n_splits": n_splits,
            "n": len(y),
            "accuracy_mean": float(np.mean([m["accuracy"] for m in fold_metrics])),
            "accuracy_std": float(np.std([m["accuracy"] for m in fold_metrics])),
            "roc_auc_mean": float(np.mean([m["roc_auc"] for m in fold_metrics])),
            "roc_auc_std": float(np.std([m["roc_auc"] for m in fold_metrics])),
            "mcc_mean": float(np.mean([m["mcc"] for m in fold_metrics])),
            "mcc_std": float(np.std([m["mcc"] for m in fold_metrics])),
        }
    return results


def evaluate(model: Any, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Compute classification metrics for a fitted model on (X, y)."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
        "n": len(y),
        "n_positive": int(y.sum()),
    }
