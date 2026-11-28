"""DNA sequence validation and basic sequence statistics.

All functions here are pure (no I/O, no model state) so they are easy to test.
Sequences are handled as plain strings over the alphabet {A, C, G, T}.
"""

VALID_BASES = frozenset("ACGT")

# Canonical E. coli sigma70 promoter motifs (for documentation / feature notes).
# The -35 hexamer (TTGACA) and -10 hexamer (TATAAT) are 6-mers, which is why
# k=6 features are included in the default feature set.
SIGMA70_MINUS35 = "TTGACA"
SIGMA70_MINUS10 = "TATAAT"


def validate_sequence(sequence: str) -> str:
    """Validate a DNA sequence and return its canonical upper-case form.

    Rules: non-empty, only A/C/G/T (case-insensitive input is accepted and
    upper-cased). Whitespace around the sequence is stripped; whitespace
    *inside* the sequence is rejected. Anything else raises ValueError.
    """
    if sequence is None:
        raise ValueError("sequence must be a non-empty string of A/C/G/T")
    seq = str(sequence).strip().upper()
    if not seq:
        raise ValueError("sequence must be a non-empty string of A/C/G/T")
    bad = sorted(set(seq) - VALID_BASES)
    if bad:
        raise ValueError(
            f"sequence contains non-ACGT characters: {bad}. "
            "Only A, C, G, T are allowed (N / ambiguous bases are rejected)."
        )
    return seq


def gc_content(sequence: str) -> float:
    """Fraction of G/C bases in a validated sequence (0.0-1.0)."""
    seq = validate_sequence(sequence)
    return (seq.count("G") + seq.count("C")) / len(seq)


def has_motif(sequence: str, motif: str) -> bool:
    """True if the (validated) motif occurs anywhere in the sequence."""
    seq = validate_sequence(sequence)
    motif = validate_sequence(motif)
    return motif in seq
