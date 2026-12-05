"""Command-line interface: train / evaluate / predict.

Usage:
  python -m dna_promoter train [--data data/ipromoter2l.csv]
                               [--external data/test_sigma70.parquet]
                               [--out models]
  python -m dna_promoter evaluate --model models/best_model.joblib
                                  [--data data/ipromoter2l.csv]
                                  [--external data/test_sigma70.parquet]
  python -m dna_promoter predict --sequence TTGACANNNNNNTATAAT... [--model ...]
                                 [--json]
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib

from . import data as data_mod
from . import features as feat
from . import models as models_mod
from . import sequences as seq_mod
from .pssm import PromoterPSSM
from .train import run_training

DEFAULT_DATA = Path("data") / "ipromoter2l.csv"
DEFAULT_EXTERNAL = Path("data") / "test_sigma70.parquet"
DEFAULT_MODEL = Path("models") / "best_model.joblib"


def _load_artifact(model_path: Path) -> dict[str, Any]:
    artifact: dict[str, Any] = joblib.load(model_path)
    return artifact


def _model_and_features(
    artifact: dict[str, Any],
) -> tuple[Any, tuple[int, ...], tuple[tuple[int, int], ...], PromoterPSSM | None,
           bool]:
    """Return (model, ks, windows, pssm, geometry) from a saved artifact.

    Older artifacts lack 'windows'/'pssm'/'geometry'; they fall back to the
    current defaults (no PSSM, no geometry), so they stay usable.
    """
    ks = tuple(artifact["ks"])
    windows = tuple(tuple(w) for w in artifact.get("windows", feat.DEFAULT_WINDOWS))
    return (artifact["model"], ks, windows, artifact.get("pssm"),
            bool(artifact.get("geometry", False)))


def cmd_train(args: argparse.Namespace) -> int:
    report = run_training(args.data, args.external, out_dir=args.out, seed=args.seed)
    print(f"best model (by validation ROC-AUC): {report['best_model']}")
    for name, m in report["test"].items():
        print(
            f"test  {name:13s} acc={m['accuracy']:.4f} roc_auc={m['roc_auc']:.4f} "
            f"mcc={m['mcc']:.4f} sens={m['sensitivity']:.4f} "
            f"spec={m['specificity']:.4f}"
        )
    for name, m in report["cross_validation"].items():
        print(
            f"cv5   {name:13s} acc={m['accuracy_mean']:.4f}±{m['accuracy_std']:.4f} "
            f"roc_auc={m['roc_auc_mean']:.4f}±{m['roc_auc_std']:.4f} "
            f"mcc={m['mcc_mean']:.4f}±{m['mcc_std']:.4f} "
            f"(train split, n={m['n']})"
        )
    gs = report.get("hyperparameter_search")
    if gs:
        b = gs["best"]
        print(
            f"grid search lightgbm: best num_leaves={b['params']['num_leaves']} "
            f"lr={b['params']['learning_rate']} "
            f"min_child_samples={b['params']['min_child_samples']} "
            f"val roc_auc={b['validation']['roc_auc']:.4f} "
            f"mcc={b['validation']['mcc']:.4f} "
            f"(adopted={gs['adopted']}, {report['grid_search_seconds']}s)"
        )
    if report["external_test_sigma70_best_model"]:
        e = report["external_test_sigma70_best_model"]
        print(
            f"external test_sigma70 ({report['best_model']}): acc={e['accuracy']:.4f} "
            f"roc_auc={e['roc_auc']:.4f} mcc={e['mcc']:.4f}"
        )
    print(f"total wall-clock: {report['total_seconds']}s "
          f"(see {Path(args.out) / 'metrics.json'})")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    artifact = _load_artifact(Path(args.model))
    model, ks, windows, pssm, geometry = _model_and_features(artifact)
    if args.external:
        df = data_mod.load_test_sigma70(args.external)
        X = feat.featurize_many(df["sequence"], ks, windows, pssm, geometry)
        res = models_mod.evaluate(model, X, df["label"].to_numpy())
        print(json.dumps({"external_test_sigma70": res}, indent=2))
        return 0
    df = data_mod.load_ipromoter2l(args.data)
    if args.external_for_decontam:
        ext = data_mod.load_test_sigma70(args.external_for_decontam)
        df, _ = data_mod.decontaminate(df, ext)
    _, _, test_df = data_mod.stratified_split(df, seed=artifact.get("random_seed", 42))
    X = feat.featurize_many(test_df["sequence"], ks, windows, pssm, geometry)
    res = models_mod.evaluate(model, X, test_df["label"].to_numpy())
    print(json.dumps({"held_out_test": res}, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    artifact = _load_artifact(Path(args.model))
    model, ks, windows, pssm, geometry = _model_and_features(artifact)
    try:
        seq = seq_mod.validate_sequence(args.sequence)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    X = feat.featurize(seq, ks, windows, pssm, geometry).reshape(1, -1)
    proba = float(model.predict_proba(X)[0, 1])
    label = "promoter" if proba >= 0.5 else "non-promoter"
    result = {
        "sequence": seq,
        "length": len(seq),
        "promoter_probability": round(proba, 4),
        "label": label,
        "model": artifact["model_name"],
    }
    if getattr(args, "json", False):
        print(json.dumps(result))
    else:
        print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dna-promoter",
        description="CPU-only E. coli sigma70 promoter classifier.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train all models and save the best.")
    p_train.add_argument("--data", default=str(DEFAULT_DATA))
    p_train.add_argument(
        "--external", default=str(DEFAULT_EXTERNAL),
        help="External test_sigma70 parquet for decontamination + eval.",
    )
    p_train.add_argument("--out", default="models")
    p_train.add_argument("--seed", type=int, default=data_mod.RANDOM_SEED)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved model.")
    p_eval.add_argument("--model", default=str(DEFAULT_MODEL))
    p_eval.add_argument("--data", default=str(DEFAULT_DATA))
    p_eval.add_argument("--external", default=None,
                        help="Evaluate on the external test_sigma70 set instead.")
    p_eval.add_argument("--external-for-decontam", default=None)
    p_eval.set_defaults(func=cmd_evaluate)

    p_pred = sub.add_parser("predict", help="Predict one DNA sequence.")
    p_pred.add_argument("--sequence", required=True)
    p_pred.add_argument("--model", default=str(DEFAULT_MODEL))
    p_pred.add_argument("--json", action="store_true",
                        help="Print a single-line JSON object instead of "
                        "pretty-printed JSON.")
    p_pred.set_defaults(func=cmd_predict)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
