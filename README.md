# dna-promoter-classifier

[![CI](https://github.com/Xylos-Labs/dna-promoter-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Xylos-Labs/dna-promoter-classifier/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Xylos-Labs/dna-promoter-classifier/branch/main/graph/badge.svg)](https://codecov.io/gh/Xylos-Labs/dna-promoter-classifier)

CPU-only machine-learning classifier that predicts whether an 81 bp *E. coli*
DNA sequence is a **sigma70 promoter** or a **non-promoter**.

Built by [Xylos Labs](https://github.com/Xylos-Labs) as an open-source,
reproducible ML project: no GPU needed — the full training run (all 4
models plus 5-fold cross-validation) takes ~100 seconds on a 4-core CPU.

## Results (held-out test set, n = 569)

| Model | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Logistic Regression | 0.879 | 0.929 | 0.668 | 0.729 | 0.928 |
| Random Forest | 0.886 | 0.945 | 0.674 | 0.607 | 0.977 |
| XGBoost | 0.914 | 0.949 | 0.760 | 0.757 | 0.965 |
| **LightGBM (shipped)** | **0.907** | **0.957** | **0.741** | 0.750 | 0.958 |

Full metrics, 5-fold cross-validation numbers, per-version ablations and
the independent-set evaluation are in [RESULTS.md](RESULTS.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[boosting,dev]"

# Train all models, select the best on the validation set, save it
python -m dna_promoter train

# Predict one sequence (81 bp, A/C/G/T only)
python -m dna_promoter predict --sequence AATTGACCGCTATCCTGTAGTGATGTTGCCAGAGTTACGCGCGCGTAAAGTAAGGTAA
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

**Features (5,190 total).**

- Global k-mer frequencies, k = 3, 4, 6 (4,416 features). k = 6 captures the
  canonical -35 (`TTGACA`) and -10 (`TATAAT`) hexamers.
- Windowed 4-mer frequencies: three 27 bp windows (-60..-34, -33..-7,
  -6..+20), 768 features.
- GC content (1 feature).
- Promoter PSSM: 5 features (max log-odds score, mean top-3 score, position
  of best window, count of windows above threshold, score entropy). The PSSM
  is fitted on training promoters only and stored inside the saved model, so
  prediction needs no extra files.

**Models.** Logistic Regression, Random Forest (300 trees), XGBoost and
LightGBM (300 rounds each). Model selection uses the validation set only
(best ROC-AUC); the test set is reported once, for every model. Stratified
5-fold cross-validation on the training split is reported alongside the
held-out test numbers in `models/metrics.json` (`cross_validation`).

**Honest numbers.** On the held-out test set the shipped LightGBM model
scores ROC-AUC 0.957. On the independent `test_sigma70` set (1,864
sequences, composition-matched negatives) it scores ROC-AUC 0.681 — the
negatives there are deliberately hard and do not occur in a genome scan.
See [RESULTS.md](RESULTS.md) for the full story, including why the gap
is expected and what the model is (and isn't) for.

## Layout

```
data/               iPromoter-2L CSV + test_sigma70 parquet (see DATA_SOURCES.md)
models/             best_model.joblib (LightGBM + PSSM) + metrics.json
scripts/            one-off analysis scripts (not part of the package)
src/dna_promoter/   package: data, sequences, features, pssm, models, train, CLI
tests/              pytest: features, validation, PSSM, smoke training, CLI, cross-validation
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and pull requests are
welcome; please include a failing test where relevant.

## License

MIT — see [LICENSE](LICENSE).
