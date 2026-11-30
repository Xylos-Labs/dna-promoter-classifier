"""CLI tests: `predict` works end-to-end with a small trained model.

A tiny synthetic model is trained in a temp dir (fast, no real data), then
the CLI is invoked as a subprocess exactly as a user would run it.
"""

import json
import random
import subprocess
import sys

import joblib
import numpy as np

from dna_promoter import features as feat
from dna_promoter.models import get_models


def _realistic_promoter(seed: int = 123) -> str:
    """One 81 bp promoter: random background, motifs at the training positions."""
    rng = random.Random(seed)
    seq = [rng.choice("ACGT") for _ in range(81)]
    seq[20:26] = list("TTGACA")
    seq[55:61] = list("TATAAT")
    return "".join(seq)


PROMOTER = _realistic_promoter()


def _train_tiny_model(path):
    rng = random.Random(0)
    bases = "ACGT"
    pos = []
    for _ in range(30):
        seq = [rng.choice(bases) for _ in range(81)]
        seq[20:26] = list("TTGACA")
        seq[55:61] = list("TATAAT")
        pos.append("".join(seq))
    neg = ["".join(rng.choice(bases) for _ in range(81)) for _ in range(30)]
    X = feat.featurize_many(pos + neg)
    y = np.array([1] * 30 + [0] * 30)
    model = get_models()["logreg"]
    model.fit(X, y)
    joblib.dump({"model": model, "model_name": "logreg",
                 "ks": feat.DEFAULT_KS, "feature_dim": feat.feature_dim()}, path)


def test_cli_predict_promoter(tmp_path):
    model_path = tmp_path / "model.joblib"
    _train_tiny_model(model_path)
    result = subprocess.run(
        [sys.executable, "-m", "dna_promoter", "predict",
         "--sequence", PROMOTER, "--model", str(model_path)],
        check=False, capture_output=True, text=True, cwd=".",
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["label"] == "promoter"
    assert out["promoter_probability"] > 0.5
    assert out["length"] == 81


def test_cli_predict_rejects_bad_sequence(tmp_path):
    model_path = tmp_path / "model.joblib"
    _train_tiny_model(model_path)
    result = subprocess.run(
        [sys.executable, "-m", "dna_promoter", "predict",
         "--sequence", "ACGTNACGT", "--model", str(model_path)],
        check=False, capture_output=True, text=True, cwd=".",
    )
    assert result.returncode == 2
    assert "non-ACGT" in result.stderr


def test_cli_predict_json_flag(tmp_path):
    model_path = tmp_path / "model.joblib"
    _train_tiny_model(model_path)
    result = subprocess.run(
        [sys.executable, "-m", "dna_promoter", "predict",
         "--sequence", PROMOTER, "--model", str(model_path), "--json"],
        check=False, capture_output=True, text=True, cwd=".",
    )
    assert result.returncode == 0, result.stderr
    assert "\n" not in result.stdout.strip()
    out = json.loads(result.stdout)
    assert out["sequence"] == PROMOTER
    assert out["label"] == "promoter"
    assert out["promoter_probability"] > 0.5
    assert out["length"] == 81


def test_cli_predict_default_is_pretty_json(tmp_path):
    model_path = tmp_path / "model.joblib"
    _train_tiny_model(model_path)
    result = subprocess.run(
        [sys.executable, "-m", "dna_promoter", "predict",
         "--sequence", PROMOTER, "--model", str(model_path)],
        check=False, capture_output=True, text=True, cwd=".",
    )
    assert result.returncode == 0, result.stderr
    assert "\n" in result.stdout.strip()
    out = json.loads(result.stdout)
    assert out["label"] == "promoter"
    assert out["promoter_probability"] > 0.5
