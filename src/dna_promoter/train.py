"""Training orchestration: decontaminate, split, featurise, fit, select, report.

Pipeline:
  1. Load iPromoter-2L CSV (sigma70 vs non-promoter, 81 bp).
  2. Decontaminate against the external test_sigma70 set (drop the 762
     overlapping sigma70 promoters) so the external set stays a fair check.
  3. Stratified 70/15/15 train/val/test split, fixed seed 42.
  4. Featurise with k-mer frequencies (k=3,4,6) + windowed 4-mers + PSSM
     + promoter geometry features + GC content.
  5. Fit every model; select the best on the VALIDATION set (ROC-AUC,
     MCC as tie-break). The test set is touched only for final reporting.
  6. Evaluate the selected model (and every model, for the report) on the
     held-out test set and on the external test_sigma70 set.
  7. Run stratified 5-fold cross-validation on the TRAINING split only and
     report mean +/- std per model, alongside the held-out test numbers.
  8. Save the best model (joblib) and metrics (JSON).
"""

import json
import time
from pathlib import Path
from typing import Any

import joblib

from . import data as data_mod
from . import features as feat
from . import models as models_mod
from .geometry import N_GEOMETRY_FEATURES
from .pssm import PromoterPSSM

DEFAULT_MODEL_PATH = Path("models") / "best_model.joblib"
DEFAULT_METRICS_PATH = Path("models") / "metrics.json"


def run_training(
    data_csv: str | Path,
    external_parquet: str | Path | None,
    out_dir: str | Path = "models",
    seed: int = data_mod.RANDOM_SEED,
) -> dict[str, Any]:
    """Run the full training pipeline and return the metrics report dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    df = data_mod.load_ipromoter2l(data_csv)
    n_primary = len(df)
    n_pos_primary = int((df["label"] == 1).sum())

    removed: set[str] = set()
    external = None
    if external_parquet is not None:
        external = data_mod.load_test_sigma70(external_parquet)
        df, removed = data_mod.decontaminate(df, external)

    train_df, val_df, test_df = data_mod.stratified_split(df, seed=seed)

    # PSSM is fitted on TRAINING promoters only -- never on val/test --
    # so no information from the evaluation sets leaks into the features.
    pssm = PromoterPSSM().fit(train_df.loc[train_df["label"] == 1, "sequence"])
    n_pssm_fit = int((train_df["label"] == 1).sum())

    X_train = feat.featurize_many(train_df["sequence"], pssm=pssm, geometry=True)
    X_val = feat.featurize_many(val_df["sequence"], pssm=pssm, geometry=True)
    X_test = feat.featurize_many(test_df["sequence"], pssm=pssm, geometry=True)
    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    models = models_mod.get_models(random_state=seed)
    val_results: dict[str, dict] = {}
    fit_seconds: dict[str, float] = {}
    fitted: dict[str, object] = {}
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds[name] = round(time.perf_counter() - t0, 2)
        fitted[name] = model
        val_results[name] = models_mod.evaluate(model, X_val, y_val)

    # Day 7: small LightGBM grid search, selected on the validation set
    # only. If the best config beats the shipped baseline on validation
    # (ROC-AUC, MCC tie-break), it replaces the baseline LightGBM for
    # test evaluation and model selection; otherwise the baseline stays.
    grid_search: dict[str, Any] | None = None
    grid_search_seconds = 0.0
    if "lightgbm" in models:
        t_gs0 = time.perf_counter()
        grid_search = models_mod.grid_search_lightgbm(
            X_train, y_train, X_val, y_val, seed=seed
        )
        grid_search_seconds = round(time.perf_counter() - t_gs0, 2)
        if grid_search is not None:
            best_cfg = grid_search["best"]
            baseline_val = val_results["lightgbm"]
            best_val = best_cfg["validation"]
            if (best_val["roc_auc"], best_val["mcc"]) > (
                baseline_val["roc_auc"],
                baseline_val["mcc"],
            ):
                tuned = models_mod.make_lightgbm(
                    best_cfg["params"], random_state=seed
                )
                tuned.fit(X_train, y_train)
                fitted["lightgbm"] = tuned
                val_results["lightgbm"] = best_val
                grid_search["adopted"] = True
            else:
                grid_search["adopted"] = False

    # Model selection on the validation set only: best ROC-AUC, MCC tie-break.
    best_name = max(
        val_results,
        key=lambda n: (val_results[n]["roc_auc"], val_results[n]["mcc"]),
    )
    best_model = fitted[best_name]

    test_results = {
        name: models_mod.evaluate(m, X_test, y_test) for name, m in fitted.items()
    }

    # 5-fold CV on the TRAINING split only (n=2654): the validation and
    # test sets stay untouched, so the CV numbers are a property of the
    # training data and are reported alongside the held-out test numbers,
    # never instead of them.
    t_cv0 = time.perf_counter()
    cv_results = models_mod.cross_validate(models, X_train, y_train, seed=seed)
    cv_seconds = round(time.perf_counter() - t_cv0, 2)

    external_results: dict[str, Any] | None = None
    if external is not None:
        X_ext = feat.featurize_many(external["sequence"], pssm=pssm, geometry=True)
        external_results = models_mod.evaluate(
            best_model, X_ext, external["label"].to_numpy()
        )

    total_seconds = round(time.perf_counter() - t_start, 2)

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "ks": feat.DEFAULT_KS,
            "windows": [list(w) for w in feat.DEFAULT_WINDOWS],
            "pssm": pssm,
            "geometry": True,
            "feature_dim": feat.feature_dim(
                pssm_dim=pssm.n_features, geometry_dim=N_GEOMETRY_FEATURES
            ),
            "random_seed": seed,
        },
        out_dir / "best_model.joblib",
    )

    report = {
        "dataset": {
            "source": "iPromoter-2L benchmark (Liu et al., Bioinformatics 2018)",
            "primary_n": n_primary,
            "primary_n_positive": n_pos_primary,
            "decontamination_removed": len(removed),
            "n_after_decontamination": len(df),
            "n_positive_after_decontamination": int((df["label"] == 1).sum()),
            "sequence_length_bp": 81,
            "split": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "seed": seed,
        },
        "features": {
            "ks": list(feat.DEFAULT_KS),
            "windows": [list(w) for w in feat.DEFAULT_WINDOWS],
            "window_k": feat.WINDOW_K,
            "pssm_features": pssm.n_features,
            "pssm_fit_on_n_train_promoters": n_pssm_fit,
            "geometry_features": N_GEOMETRY_FEATURES,
            "dim": feat.feature_dim(
                pssm_dim=pssm.n_features, geometry_dim=N_GEOMETRY_FEATURES
            ),
        },
        "fit_seconds": fit_seconds,
        "cv_seconds": cv_seconds,
        "grid_search_seconds": grid_search_seconds,
        "hyperparameter_search": grid_search,
        "total_seconds": total_seconds,
        "validation": val_results,
        "cross_validation": cv_results,
        "test": test_results,
        "best_model": best_name,
        "external_test_sigma70_best_model": external_results,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    return report
