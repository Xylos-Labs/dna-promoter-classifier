"""Tests for k-mer feature extraction."""

import numpy as np
import pytest

from dna_promoter.features import (
    DEFAULT_KS,
    feature_dim,
    featurize,
    featurize_many,
    kmer_frequencies,
    kmer_vocab,
)


def test_vocab_sizes():
    assert len(kmer_vocab(3)) == 64
    assert len(kmer_vocab(4)) == 256
    assert len(kmer_vocab(6)) == 4096
    assert kmer_vocab(2)[:3] == ["AA", "AC", "AG"]


def test_kmer_frequencies_sum_to_one():
    vec = kmer_frequencies("ACGTACGTACGT", 3)
    assert vec.shape == (64,)
    assert vec.sum() == pytest.approx(1.0)


def test_kmer_frequencies_homopolymer():
    vec = kmer_frequencies("AAAAAAAAAA", 3)
    assert vec[kmer_vocab(3).index("AAA")] == pytest.approx(1.0)
    assert vec.sum() == pytest.approx(1.0)


def test_kmer_frequencies_rejects_short_sequence():
    with pytest.raises(ValueError):
        kmer_frequencies("AC", 3)


def test_featurize_dim():
    assert featurize("ACGTACGTAC").shape == (feature_dim(),)
    # global k-mers (64 + 256 + 4096) + windowed 4-mers (3 x 256) + GC (1)
    assert feature_dim(DEFAULT_KS) == 64 + 256 + 4096 + 3 * 256 + 1


def test_windowed_features_capture_position():
    # Same k-mer content, different position: a TATAAT in the middle window
    # must change the windowed part of the vector (but not the global part).
    a = "A" * 44 + "TATAAT" + "A" * 31          # TATAAT at 44-49 (middle window)
    b = "A" * 5 + "TATAAT" + "A" * 70           # TATAAT at 5-10 (upstream window)
    va, vb = featurize(a), featurize(b)
    assert va.shape == vb.shape == (feature_dim(),)
    global_dim = 64 + 256 + 4096
    assert np.allclose(va[:global_dim], vb[:global_dim])  # global k-mers identical
    assert not np.allclose(va[global_dim:-1], vb[global_dim:-1])  # windows differ


def test_featurize_many_shape():
    seqs = [
        "ACGTACGTAC",
        "TTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGG"
        "TTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGGA",
    ]
    X = featurize_many(seqs)
    assert X.shape == (2, feature_dim())
    assert np.all((X >= 0) & (X <= 1))


def test_gc_content_is_last_feature():
    # All-GC sequence: GC feature must be 1.0; all-AT sequence: 0.0.
    assert featurize("GCGCGCGCGC")[-1] == pytest.approx(1.0)
    assert featurize("ATATATATAT")[-1] == pytest.approx(0.0)
