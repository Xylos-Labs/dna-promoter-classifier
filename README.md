# dna-promoter-classifier

[![CI](https://github.com/Xylos-Labs/dna-promoter-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Xylos-Labs/dna-promoter-classifier/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Xylos-Labs/dna-promoter-classifier/branch/main/graph/badge.svg)](https://codecov.io/gh/Xylos-Labs/dna-promoter-classifier)

CPU-only machine-learning classifier that predicts whether an 81 bp *E. coli*
DNA sequence is a **sigma70 promoter** or a **non-promoter**.

Built by [Xylos Labs](https://github.com/Xylos-Labs) as an open-source,
reproducible ML project: no GPU needed — the full training run (all 4
models plus 5-fold cross-validation and a small LightGBM grid search)
takes ~320 seconds on a 4-core CPU.

## Results (held-out test set, n = 569)

| Model | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Logistic Regression | 0.877 | 0.934 | 0.686 | 0.821 | 0.895 |
| Random Forest | 0.902 | 0.951 | 0.722 | 0.664 | 0.979 |
| XGBoost | 0.928 | 0.965 | 0.801 | 0.807 | 0.967 |
| **LightGBM (shipped, tuned: 63 leaves, lr 0.03)** | **0.923** | **0.962** | **0.786** | 0.793 | 0.965 |

Full metrics, 5-fold cross-validation numbers, per-version ablations and
the independent-set evaluation are in [RESULTS.md](RESULTS.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[boosting,dev]"

# Train all models, select the best on the validation set, save it
python -m dna_promoter train

# Predict one sequence (81 bp, A/C/G/T only)
python -m dna_promoter predict --sequence AATTGACCGCTATCCTGTAGTGATGTTGCCAGAGTTACGCGCGCGTAAAGTAAGGTAAATAACTGAGTGGTTATTTTAGGG
# {"promoter_probability": 0.8603, "label": "promoter", "model": "lightgbm"}

# Re-evaluate the saved model
python -m dna_promoter evaluate
python -m dna_promoter evaluate --external data/test_sigma70.parquet

# Tests
python -m pytest -q
# Lint (also runs in CI)
python -m ruff check src tests scripts
# Type check (also runs in CI)
python -m mypy src scripts
# Pre-commit checks (also runs in CI); install once with `pre-commit install`
pre-commit run --all-files
# Tests with a coverage report (also runs in CI; badge at the top of this file)
python -m pytest -q --cov=src/dna_promoter --cov-report=term-missing
```

## How it works

**Data.** The iPromoter-2L benchmark (Liu et al., *Bioinformatics* 2018):
1,694 experimentally validated *E. coli* sigma70 promoters and 2,860
non-promoters, all 81 bp in the [-60, +20] frame around the transcription
start site. 762 promoters that also appear in the independent
`test_sigma70` set were removed before splitting, so that set stays a fair
external check. Final pool: 932 promoters + 2,860 non-promoters, split
stratified 70/15/15 (train/val/test, seed 42). See
[DATA_SOURCES.md](DATA_SOURCES.md).

**Features (5,196 total).**
- Global k-mer frequencies, k = 3, 4, 6 (4,416 features). k = 6 captures the
  canonical -35 (`TTGACA`) and -10 (`TATAAT`) hexamers.
- Windowed 4-mer frequencies in three 27 bp windows (768 features) — the
  positional signal that separates promoters from composition-matched
  negatives.
- A position-specific scoring matrix (PSSM, 5 features) fitted on training
  promoters only: mean log-odds over the full sequence, in the -35 and -10
  windows, best 6-mer window, and the TSS/downstream window.
- Promoter geometry features (6 features): best -35/-10 hexamer match
  scores, their positions within the -35/-10 windows, and the spacer
  between them (length and closeness to the optimal 17 bp).
- GC content (1 feature).

**Models.** Logistic Regression, Random Forest (300 trees), XGBoost and
LightGBM (300 rounds each). Model selection uses the validation set only
(best ROC-AUC); the test set is reported once, for every model. Stratified
5-fold cross-validation on the training split is reported alongside the
held-out test numbers in `models/metrics.json` (`cross_validation`).

## Project layout

```
src/dna_promoter/   package: sequences, features, pssm, geometry, data, models, train, CLI
tests/              pytest: features, validation, PSSM, geometry, smoke training, CLI, cross-validation
scripts/            rebuild data/ipromoter2l.csv from the official supplement
data/               ipromoter2l.csv, test_sigma70.parquet (see data/README.md)
models/             best_model.joblib (LightGBM + PSSM), metrics.json
RESULTS.md          real measured results, including ablations
DATA_SOURCES.md     dataset provenance, URLs, licences
```

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data files carry their own licences —
see [DATA_SOURCES.md](DATA_SOURCES.md) and [data/README.md](data/README.md).
If you use this work, please cite Liu et al. 2018 (iPromoter-2L) and
Ligeti et al. 2024 (ProkBERT / bacterial_promoters).
