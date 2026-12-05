"""k-mer feature extraction for fixed-length DNA sequences.

Design notes
------------
* Features are normalised k-mer frequencies (counts / number of k-mers in the
  sequence), so every feature is in [0, 1] and sequences of different lengths
  remain comparable.
* Default k values are (3, 4, 6):
    - k=3 (64 features) and k=4 (256 features) capture base composition and
      short-range patterns;
    - k=6 (4,096 features) captures the canonical sigma70 promoter hexamers
      (-35: TTGACA, -10: TATAAT) and their variants.
  Total global: 64 + 256 + 4,096 = 4,416 k-mer features, plus GC content.
* Positional features: the 81 bp window is [-60, +20] around the
  transcription start site (TSS at index 60, verified on all 1,694 sigma70
  sequences). Global k-mer frequencies are position-blind, so negatives
  generated to mirror promoter composition (e.g. 3rd-order Markov chains,
  as in the external test_sigma70 set) are indistinguishable from promoters.
  Windowed 4-mer frequencies (3 windows x 256 = 768 features) give the
  model positional information: -35-like k-mers belong in the upstream
  window, -10-like k-mers in the middle window.
  Grand total: 4,416 + 768 + 1 (GC) = 5,185 features.
* Geometry features (6, opt-in via geometry=True): best -35/-10 hexamer
  match scores, their positions, and the spacer between them; see
  geometry.py. With a fitted PSSM and geometry, the total is
  4,416 + 768 + 5 + 6 + 1 = 5,196 features.
"""

from collections.abc import Iterable
from itertools import product

import numpy as np

from .geometry import geometry_features
from .pssm import PromoterPSSM
from .sequences import gc_content, validate_sequence

DEFAULT_KS = (3, 4, 6)
WINDOW_K = 4
# 81 bp window [-60, +20] around the TSS (index 60): upstream (-35 region),
# middle (spacer / -10 region), downstream (TSS + transcribed region).
DEFAULT_WINDOWS = ((0, 27), (27, 54), (54, 81))

_VOCAB_CACHE: dict[int, list[str]] = {}


def kmer_vocab(k: int) -> list[str]:
    """All 4^k k-mers over ACGT in lexicographic order (cached)."""
    if k not in _VOCAB_CACHE:
        _VOCAB_CACHE[k] = ["".join(p) for p in product("ACGT", repeat=k)]
    return _VOCAB_CACHE[k]


def feature_dim(ks: tuple[int, ...] = DEFAULT_KS,
                windows: tuple[tuple[int, int], ...] = DEFAULT_WINDOWS,
                pssm_dim: int = 0, geometry_dim: int = 0) -> int:
    """Number of features produced by featurize() for the given settings."""
    kmer_dim = 0
    for k in ks:
        # int() because int.__pow__ is typed as returning Any.
        kmer_dim += int(4 ** k)
    return (kmer_dim + len(windows) * int(4 ** WINDOW_K)
            + pssm_dim + geometry_dim + 1)  # +1 GC


def kmer_frequencies(sequence: str, k: int) -> np.ndarray:
    """Normalised frequency vector of all k-mers in one sequence."""
    seq = validate_sequence(sequence)
    if len(seq) < k:
        raise ValueError(f"sequence length {len(seq)} is shorter than k={k}")
    vocab = kmer_vocab(k)
    index = {mer: i for i, mer in enumerate(vocab)}
    counts = np.zeros(len(vocab), dtype=np.float64)
    n = len(seq) - k + 1
    for i in range(n):
        counts[index[seq[i:i + k]]] += 1
    return counts / n


def featurize(sequence: str, ks: tuple[int, ...] = DEFAULT_KS,
              windows: tuple[tuple[int, int], ...] = DEFAULT_WINDOWS,
              pssm: PromoterPSSM | None = None,
              geometry: bool = False) -> np.ndarray:
    """Feature vector: global k-mers + windowed 4-mers + PSSM + geometry + GC.

    `pssm` is an optional fitted PromoterPSSM; when None, no PSSM features
    are appended (the vector is then 5 features shorter). `geometry`
    appends the 6 promoter-geometry features from geometry.py.
    """
    parts = [kmer_frequencies(sequence, k) for k in ks]
    seq = validate_sequence(sequence)
    for lo, hi in windows:
        sub = seq[lo:hi]
        if len(sub) >= WINDOW_K:
            parts.append(kmer_frequencies(sub, WINDOW_K))
        else:
            # Sequence shorter than this window: no signal from the window.
            parts.append(np.zeros(4 ** WINDOW_K, dtype=np.float64))
    if pssm is not None:
        parts.append(pssm.transform([seq])[0])
    if geometry:
        parts.append(geometry_features(seq))
    parts.append(np.array([gc_content(sequence)], dtype=np.float64))
    return np.concatenate(parts)


def featurize_many(sequences: Iterable[str],
                   ks: tuple[int, ...] = DEFAULT_KS,
                   windows: tuple[tuple[int, int], ...] = DEFAULT_WINDOWS,
                   pssm: PromoterPSSM | None = None,
                   geometry: bool = False) -> np.ndarray:
    """Feature matrix (n_sequences x feature_dim) for a list of sequences."""
    rows = [featurize(s, ks, windows, pssm, geometry) for s in sequences]
    return np.vstack(rows)
