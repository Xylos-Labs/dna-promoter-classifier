"""Dataset loading, decontamination and splitting.

Primary dataset: the iPromoter-2L benchmark (Liu et al., Bioinformatics 2018),
sigma70 promoters (label 1) vs non-promoters (label 0), all 81 bp.
See DATA_SOURCES.md for provenance, URLs and licence notes.

Decontamination: 762 of the 1,864 sequences in the independent Hugging Face
test_sigma70 split (neuralbioinfo/bacterial_promoters, the set BACPRO-ML was
evaluated on) are exact duplicates of iPromoter-2L sigma70 promoters. To keep
that external set a fair comparison, those 762 sequences are removed from the
iPromoter-2L data *before* splitting, so the trained model has never seen any
test_sigma70 promoter. The decontaminated training pool is therefore
932 sigma70 + 2,860 non-promoter = 3,792 sequences.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def load_ipromoter2l(path: str | Path) -> pd.DataFrame:
    """Load the parsed iPromoter-2L CSV: columns sequence, label, subset."""
    df = pd.read_csv(
        path, dtype={"sequence": str, "label": int, "subset": str}
    )
    return df


def load_test_sigma70(path: str | Path) -> pd.DataFrame:
    """Load the Hugging Face test_sigma70 parquet: columns sequence, label."""
    df = pd.read_parquet(path)
    return pd.DataFrame({
        "sequence": df["segment"].str.upper(),
        "label": df["y"].astype(int),
    })


def overlapping_promoters(primary: pd.DataFrame, external: pd.DataFrame) -> set[str]:
    """Promoter sequences present in both the primary data and an external set."""
    primary_pos = set(primary.loc[primary["label"] == 1, "sequence"])
    external_pos = set(external.loc[external["label"] == 1, "sequence"])
    return primary_pos & external_pos


def decontaminate(
    primary: pd.DataFrame, external: pd.DataFrame
) -> tuple[pd.DataFrame, set[str]]:
    """Drop primary promoters that also appear in the external set.

    Returns the filtered frame and the set of removed sequences.
    """
    overlap = overlapping_promoters(primary, external)
    mask = ~((primary["label"] == 1) & (primary["sequence"].isin(overlap)))
    return primary.loc[mask].reset_index(drop=True), overlap


def stratified_split(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / validation / test split with a fixed seed.

    The test set is held out and must never be used for model selection;
    model selection uses the validation set only.
    """
    if abs(train_frac + val_frac + TEST_FRAC - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1.0")
    train, rest = train_test_split(
        df, train_size=train_frac, stratify=df["label"], random_state=seed
    )
    val_size = val_frac / (val_frac + TEST_FRAC)
    val, test = train_test_split(
        rest, train_size=val_size, stratify=rest["label"], random_state=seed
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
