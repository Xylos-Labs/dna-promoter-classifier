"""Tests for sequence validation and statistics."""

import pytest

from dna_promoter.sequences import gc_content, has_motif, validate_sequence


def test_validate_uppercase_and_strip():
    assert validate_sequence("  acgtacgt ") == "ACGTACGT"


def test_validate_rejects_empty():
    with pytest.raises(ValueError):
        validate_sequence("")


def test_validate_rejects_ambiguous_bases():
    with pytest.raises(ValueError):
        validate_sequence("ACGTNACGT")


def test_validate_rejects_non_dna():
    with pytest.raises(ValueError):
        validate_sequence("ACGTX")


def test_validate_rejects_internal_space():
    with pytest.raises(ValueError):
        validate_sequence("ACGT ACGT")


def test_gc_content():
    assert gc_content("GGCC") == 1.0
    assert gc_content("AATT") == 0.0
    assert gc_content("ACGT") == 0.5


def test_has_motif():
    seq = "AAATTGACACCCCCTATAATAAA"
    assert has_motif(seq, "TTGACA")
    assert has_motif(seq, "TATAAT")
    assert not has_motif(seq, "GGGGGG")

















