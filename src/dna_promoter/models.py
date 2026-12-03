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
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            n_jobs=2,
            verbose=-1,
            random_state=random_state,
        )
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
