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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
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
