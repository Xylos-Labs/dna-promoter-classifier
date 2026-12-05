"""Tests for promoter geometry features (-35/-10 scores and spacer)."""

import numpy as np
import pytest

from dna_promoter.features import feature_dim, featurize
from dna_promoter.geometry import (
    MIN_SPACER,
    N_GEOMETRY_FEATURES,
    geometry_features,
)
from dna_promoter.sequences import gc_content


def _seq_with(motif35_at=None, motif10_at=None, seed=0):
    """81 bp of pseudo-random background with motifs placed at given starts."""
    rng = np.random.default_rng(seed)
    seq = list(rng.choice(list("ACGT"), size=81))
    if motif35_at is not None:
        seq[motif35_at:motif35_at + 6] = list("TTGACA")
    if motif10_at is not None:
        seq[motif10_at:motif10_at + 6] = list("TATAAT")
    return "".join(seq)


def test_feature_count():
    assert N_GEOMETRY_FEATURES == 6
    assert geometry_features(_seq_with(20, 48)).shape == (6,)


def test_canonical_motifs_score_one():
    # TTGACA at 20 (in the -35 window), TATAAT at 48 (in the -10 window).
    feats = geometry_features(_seq_with(20, 48))
    assert feats[0] == pytest.approx(1.0)
    assert feats[1] == pytest.approx(1.0)


def test_positions_scaled_within_windows():
    feats = geometry_features(_seq_with(20, 48))
    assert feats[2] == pytest.approx((20 - 15) / 10)
    assert feats[3] == pytest.approx((48 - 40) / 10)


def test_optimal_spacer_scores_one():
    # TTGACA at 25, TATAAT at 48: spacer = 48 - 25 - 6 = 17.
    feats = geometry_features(_seq_with(25, 48))
    assert feats[5] == pytest.approx(1.0)
    assert feats[4] == pytest.approx((17 - MIN_SPACER) / 20)


def test_spacer_optimal_falls_off():
    # Spacer 24 (TTGACA at 20, TATAAT at 50): |24 - 17| = 7 -> 0.0.
    feats = geometry_features(_seq_with(20, 50))
    assert feats[5] == pytest.approx(0.0)
    # Spacer 22 (TTGACA at 20, TATAAT at 48): |22 - 17| = 5 -> 0.0.
    assert geometry_features(_seq_with(20, 48))[5] == pytest.approx(0.0)
    # Spacer 19 (TTGACA at 20, TATAAT at 45): |19 - 17| = 2 -> 0.6.
    assert geometry_features(_seq_with(20, 45))[5] == pytest.approx(0.6)


def test_degenerate_motif_scores_below_one():
    # One mismatch in the -35 hexamer (TTGACC instead of TTGACA).
    seq = list(_seq_with(None, 48))
    seq[20:26] = list("TTGACC")
    feats = geometry_features("".join(seq))
    assert feats[0] == pytest.approx(5 / 6)
    assert feats[1] == pytest.approx(1.0)


def test_best_match_is_leftmost_on_ties():
    # Two perfect TTGACA copies in the window: the leftmost start wins.
    seq = list(_seq_with(15, 48))
    seq[25:31] = list("TTGACA")
    feats = geometry_features("".join(seq))
    assert feats[2] == pytest.approx(0.0)  # start 15


def test_random_sequence_scores_low():
    rng = np.random.default_rng(7)
    seq = "".join(rng.choice(list("ACGT"), size=81))
    feats = geometry_features(seq)
    assert feats[0] < 1.0 and feats[1] < 1.0
    assert np.all((feats >= 0) & (feats <= 1))


def test_short_sequence_returns_zeros():
    assert np.all(geometry_features("ACGTACGTAC") == 0.0)
    assert np.all(geometry_features("A" * 55) == 0.0)


def test_invalid_sequence_rejected():
    with pytest.raises(ValueError):
        geometry_features("ACGTNACGT" + "A" * 72)


def test_featurize_with_geometry():
    seq = _seq_with(20, 48)
    vec = featurize(seq, geometry=True)
    assert vec.shape == (feature_dim(geometry_dim=N_GEOMETRY_FEATURES),)
    # Geometry block sits just before the GC feature, which stays last.
    assert vec[-1] == pytest.approx(gc_content(seq))
    geo = vec[-7:-1]
    assert geo[0] == pytest.approx(1.0)
    assert geo[1] == pytest.approx(1.0)
    # Without geometry the vector is 6 shorter and GC is still last.
    vec0 = featurize(seq)
    assert vec0.shape == (feature_dim(),)
    assert vec0[-1] == vec[-1]


def test_featurize_geometry_all_in_unit_range():
    rng = np.random.default_rng(3)
    seqs = ["".join(rng.choice(list("ACGT"), size=81)) for _ in range(20)]
    for seq in seqs:
        assert np.all((geometry_features(seq) >= 0)
                      & (geometry_features(seq) <= 1))
