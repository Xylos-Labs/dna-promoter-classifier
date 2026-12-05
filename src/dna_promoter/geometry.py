"""Promoter geometry features: -35/-10 element scores and spacer features.

Why this exists
---------------
The PSSM captures positional enrichment, but it scores every position with
the same log-odds matrix, so it cannot say *where* the best -35 or -10
match sits or *how far apart* the two elements are. Real sigma70
promoters are built from two hexamers at a fairly strict geometry: the
-35 element (TTGACA) about 35 bp upstream of the transcription start
site (TSS), the -10 element (TATAAT) about 10 bp upstream, with a spacer
of 16-18 bp between them (17 bp is optimal). Composition-matched
negatives (e.g. the Markov-chain negatives in test_sigma70) can carry
both hexamers by chance, but rarely at the right positions with the
right spacing, so explicit geometry features add signal the PSSM and
the windowed k-mers only see indirectly.

Frame: the 81 bp window is [-60, +20] around the TSS (index 60).
Search windows match the PSSM windows in `pssm.py`:
- -35: a 6-mer starting in [15, 25] (inside the PSSM -35 window 15-31).
- -10: a 6-mer starting in [40, 50] (inside the PSSM -10 window 40-56).

Features (6, all in [0, 1]):
1. minus35_score: best TTGACA match (matches / 6) in the -35 window.
2. minus10_score: best TATAAT match (matches / 6) in the -10 window.
3. minus35_pos: best -35 start, scaled to [0, 1] within its window.
4. minus10_pos: best -10 start, scaled to [0, 1] within its window.
5. spacer: bases between the two best hexamers, scaled from [9, 29]
   to [0, 1] (9 = closest the windows allow, 29 = farthest).
6. spacer_optimal: 1.0 when the spacer is 17 bp, falling linearly to 0.0
   at |spacer - 17| >= 5.

Ties on the best match take the leftmost start (deterministic). Sequences
shorter than 56 bp cannot cover the -10 search window and get zeros.
"""

import numpy as np

from .sequences import SIGMA70_MINUS10, SIGMA70_MINUS35, validate_sequence

# Search windows for the best hexamer start (inclusive), matching the
# PSSM -35 window (15-31) and -10 window (40-56) in pssm.py.
MINUS35_STARTS = (15, 25)
MINUS10_STARTS = (40, 50)

MIN_SPACER = MINUS10_STARTS[0] - MINUS35_STARTS[1] - 6  # 9
MAX_SPACER = MINUS10_STARTS[1] - MINUS35_STARTS[0] - 6  # 29
OPTIMAL_SPACER = 17

N_GEOMETRY_FEATURES = 6


def _best_match(sequence: str, motif: str, lo: int, hi: int) -> tuple[float, int]:
    """Best (score, start) for `motif` over starts lo..hi (leftmost on ties).

    Score is matches / len(motif), in [0, 1].
    """
    best_score = -1.0
    best_start = lo
    for start in range(lo, hi + 1):
        window = sequence[start:start + len(motif)]
        matches = sum(1 for a, b in zip(window, motif) if a == b)
        score = matches / len(motif)
        if score > best_score:
            best_score = score
            best_start = start
    return best_score, best_start


def geometry_features(sequence: str) -> np.ndarray:
    """6 geometry features for one sequence (see module docstring).

    All features are in [0, 1]. Sequences shorter than 56 bp return
    zeros: they cannot cover the -10 search window.
    """
    seq = validate_sequence(sequence)
    if len(seq) < MINUS10_STARTS[1] + 6:
        return np.zeros(N_GEOMETRY_FEATURES, dtype=np.float64)
    score35, start35 = _best_match(seq, SIGMA70_MINUS35, *MINUS35_STARTS)
    score10, start10 = _best_match(seq, SIGMA70_MINUS10, *MINUS10_STARTS)
    spacer = start10 - start35 - 6
    return np.array([
        score35,
        score10,
        (start35 - MINUS35_STARTS[0]) / (MINUS35_STARTS[1] - MINUS35_STARTS[0]),
        (start10 - MINUS10_STARTS[0]) / (MINUS10_STARTS[1] - MINUS10_STARTS[0]),
        (spacer - MIN_SPACER) / (MAX_SPACER - MIN_SPACER),
        1.0 - min(abs(spacer - OPTIMAL_SPACER), 5) / 5,
    ], dtype=np.float64)
