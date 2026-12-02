# Contributing to dna-promoter-classifier

Thanks for helping improve this project. It is a small, CPU-only ML project, so
contributions that keep it reproducible and honest about its results are the
most welcome.

## Setup

```bash
git clone https://github.com/Xylos-Labs/dna-promoter-classifier.git
cd dna-promoter-classifier
python -m venv .venv && source .venv/bin/activate
pip install -e ".[boosting,dev]"
pre-commit install   # runs the lint, type-check and file-hygiene hooks on every commit
```

No GPU is needed. The full training run takes about 35 seconds on a 4-core CPU.

## Workflow

1. Fork the repo and create a branch from `main` (for example `fix/short-description`).
2. Make one focused change per pull request.
3. Run the checks before opening the PR:
   ```bash
   python -m pytest -q
   python -m ruff check src tests scripts   # lint (also runs in CI)
   python -m mypy src scripts   # type check (also runs in CI)
   pre-commit run --all-files   # same hooks CI runs, including ruff + mypy
   python -m pytest -q --cov=src/dna_promoter --cov-report=term-missing   # coverage report
   python -m dna_promoter train   # only if you changed training, features, or data handling
   ```
4. Open the PR against `main` using the pull request template. Describe what
   changed, why, and the measured results (see below).

## Rules for results

- Never report a number you did not measure by running the code. If you change
  the model, features, or data, re-run training and evaluation and paste the
  real output.
- Model selection uses the validation set only. The held-out test set is
  reported once, for every model. Do not tune on the test set.
- If you compare against a published baseline, say whether the comparison is on
  the same data and protocol. If it is not directly comparable, say so.
- The external `test_sigma70` set stays a fair check: never train on it, and
  never add sequences that duplicate it to the training pool (see `DATA_SOURCES.md`).

## Data licences

The code is MIT. The data files carry their own licences (see `DATA_SOURCES.md`
and `data/README.md`). Do not add a dataset whose licence you cannot state.
The iPromoter-2L CSV has no explicit open licence statement and is redistributed
for non-commercial research with citation; do not re-license it.

## Style

- Python 3.10+, standard library style, 4-space indents, type hints on public
  functions.
- Keep functions small and pure where possible; put I/O at the edges (CLI,
  `train.py`).
- Add or update tests for every behaviour change. The suite must stay green.

## Reporting security issues

Do not open a public issue for a security problem. See `SECURITY.md`.

## Code of conduct

Be kind and direct. See `CODE_OF_CONDUCT.md`.
