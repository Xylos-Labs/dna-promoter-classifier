"""Position-specific scoring matrix (PSSM) features for promoter detection.

Why this exists
---------------
Global k-mer frequencies are position-blind. Negatives generated to mirror
promoter composition (e.g. 3rd-order Markov chains trained on promoters, as
in the external test_sigma70 set) have near-identical k-mer composition to
real promoters, so a k-mer-only model scores them like promoters
(ROC-AUC ~0.50-0.56 on that set). Real promoters, however, concentrate
their signal at specific positions: the -35 hexamer ~35 bp upstream of the
transcription start site (TSS) and the -10 hexamer ~10 bp upstream. A PSSM
built from training promoters captures that *positional* enrichment, which
composition-matched negatives do not reproduce.

The PSSM is fitted on training promoters ONLY (never on validation/test),
and is stored inside the saved model artifact so prediction uses the same
matrix.
"""

from collections.abc import Iterable

import numpy as np

from .sequences import validate_sequence

BASES = "ACGT"
_BASE_INDEX = {b: i for i, b in enumerate(BASES)}


class PromoterPSSM:
    """Log-odds position-specific scoring matrix for fixed-length sequences."""

    def __init__(self, pseudocount: float = 0.5):
        self.pseudocount = pseudocount
        self.log_odds_: np.ndarray | None = None  # (length, 4)
        self.length_: int | None = None

    def fit(self, sequences: Iterable[str]) -> "PromoterPSSM":
        seqs = [validate_sequence(s) for s in sequences]
        lengths = {len(s) for s in seqs}
        if len(lengths) != 1:
            raise ValueError(f"PSSM needs fixed-length sequences, got {lengths}")
        length = lengths.pop()
        counts = np.full((length, 4), self.pseudocount, dtype=np.float64)
        for s in seqs:
            for i, base in enumerate(s):
                counts[i, _BASE_INDEX[base]] += 1
        freq = counts / counts.sum(axis=1, keepdims=True)
        background = np.array([np.mean([s.count(b) for s in seqs]) / length
                               for b in BASES])
        self.log_odds_ = np.log2(freq / background)
        self.length_ = length
        return self

    def _position_scores(self, seq: str) -> np.ndarray:
        """Per-position log-odds score of one sequence."""
        if self.log_odds_ is None:
            raise ValueError("PSSM is not fitted")
        return np.array([self.log_odds_[i, _BASE_INDEX[b]]
                         for i, b in enumerate(validate_sequence(seq))])

    def transform(self, sequences: Iterable[str]) -> np.ndarray:
        """PSSM features for each sequence (n_sequences x 5).

        Features: mean log-odds over the full sequence; mean log-odds in the
        -35 window (positions 15-31) and -10 window (positions 40-56) of the
        81 bp [-60, +20] frame (TSS at index 60); best 6-mer window score
        anywhere; mean log-odds in the TSS/downstream window (55-70).
        """
        if self.log_odds_ is None:
            raise ValueError("PSSM is not fitted")
        rows = []
        for s in sequences:
            scores = self._position_scores(s)
            best6 = max(scores[i:i + 6].sum() for i in range(len(scores) - 5))
            rows.append([
                float(scores.mean()),
                float(scores[15:31].mean()),
                float(scores[40:56].mean()),
                float(best6),
                float(scores[55:70].mean()),
            ])
        return np.array(rows, dtype=np.float64)

    @property
    def n_features(self) -> int:
        return 5
