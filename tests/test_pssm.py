"""Tests for the promoter PSSM (position-specific scoring matrix)."""

import random

import numpy as np
import pytest

from dna_promoter.pssm import PromoterPSSM


def _promoter_like(n: int = 60, seed: int = 0):
    """Synthetic promoters: random background, motifs at fixed positions."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        seq = [rng.choice("ACGT") for _ in range(81)]
        seq[20:26] = list("TTGACA")
        seq[50:56] = list("TATAAT")
        out.append("".join(seq))
    return out


def _random_seqs(n: int = 60, seed: int = 1):
    rng = random.Random(seed)
    return ["".join(rng.choice("ACGT") for _ in range(81)) for _ in range(n)]


def test_fit_requires_fixed_length():
    with pytest.raises(ValueError):
        PromoterPSSM().fit(["ACGT", "ACGTA"])


def test_transform_before_fit_raises():
    with pytest.raises(ValueError):
        PromoterPSSM().transform(["ACGTACGT"])


def test_transform_shape_and_features():
    pssm = PromoterPSSM().fit(_promoter_like())
    X = pssm.transform(_promoter_like(5, seed=9))
    assert X.shape == (5, 5)
    assert np.all(np.isfinite(X))


def test_promoters_score_higher_than_random():
    """A PSSM fitted on motif promoters must score promoters above random DNA."""
    pssm = PromoterPSSM().fit(_promoter_like())
    pos = pssm.transform(_promoter_like(50, seed=7))[:, 0]  # mean log-odds
    neg = pssm.transform(_random_seqs(50))[:, 0]
    assert pos.mean() > neg.mean() + 0.1


def test_minus10_window_scores_motif():
    pssm = PromoterPSSM().fit(_promoter_like())
    # -10 window feature (index 2) of a motif promoter beats a random sequence.
    pos = pssm.transform(_promoter_like(20, seed=7))[:, 2]
    neg = pssm.transform(_random_seqs(20))[:, 2]
    assert pos.mean() > neg.mean()
