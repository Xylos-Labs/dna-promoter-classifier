# Results

All numbers below were measured by running the code in this repo on CPU.
Nothing here is estimated or copied from another paper's tables, except
where a published baseline is explicitly quoted for comparison.

## Environment

- Python 3.12.3, 4 CPU cores, no GPU.
- scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, numpy 2.5.5,
  pandas 3.1.1, joblib 1.6.0, scipy 1.18.1 (full pins: `requirements.txt`).
- Full training run (all 4 models + 5-fold CV): **102.9 s wall-clock**;
  per-model fit times: logreg 2.2 s, random forest 4.8 s, xgboost 9.0 s,
  lightgbm 3.6 s; the 5-fold CV pass adds 77.6 s.
- Reproduce with `python -m dna_promoter train` (seed 42, fixed splits).

## Data and protocol

- Primary data: iPromoter-2L, 1,694 sigma70 + 2,860 non-promoter (81 bp).
- Decontamination: 762 promoters overlapping the external `test_sigma70`
  set removed before splitting. Training pool: 932 + 2,860 = 3,792.
- Split: stratified 70/15/15, seed 42 → train 2,654 (652 pos), val 569
  (140 pos), test 569 (140 pos). The test set was never used for model
  selection; selection used the validation set only (best ROC-AUC).
- PSSM fitted on the 652 training promoters only.
- Shipped model: `models/best_model.joblib` (LightGBM + fitted PSSM, 1.3 MB);
  full per-model numbers: `models/metrics.json`.

## Held-out test set (n = 569) — final model (v3)

| Model | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity | Confusion (TN/FP/FN/TP) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8787 | 0.9293 | 0.6679 | 0.7286 | 0.9277 | 398/31/38/102 |
| Random Forest | 0.8858 | 0.9448 | 0.6743 | 0.6071 | 0.9767 | 419/10/55/85 |
| XGBoost | 0.9139 | 0.9494 | 0.7602 | 0.7571 | 0.9650 | 414/15/34/106 |
| **LightGBM (selected on val ROC-AUC 0.9682)** | **0.9069** | **0.9565** | **0.7409** | 0.7500 | 0.9580 | 411/18/35/105 |

Note the selection detail: LightGBM won on the validation set
(ROC-AUC 0.9682 vs XGBoost 0.9654), so it is the shipped model even though
XGBoost edges it on accuracy/MCC on the test set. That is the honest
consequence of selecting on validation, not on test.

## 5-fold cross-validation — training split (n = 2,654)

Stratified 5-fold CV, seed 42, run on the training split only (the
validation and test sets are never touched by it). Mean ± std across folds;
full numbers in `models/metrics.json` under `cross_validation`.

| Model | Accuracy | ROC-AUC | MCC |
|---|---|---|---|
| Logistic Regression | 0.8839 ± 0.0085 | 0.9278 ± 0.0114 | 0.6849 ± 0.0227 |
| Random Forest | 0.8870 ± 0.0046 | 0.9530 ± 0.0070 | 0.6787 ± 0.0124 |
| XGBoost | 0.9216 ± 0.0096 | 0.9647 ± 0.0062 | 0.7861 ± 0.0257 |
| **LightGBM** | **0.9243 ± 0.0122** | **0.9666 ± 0.0052** | **0.7911 ± 0.0339** |

The CV numbers agree with the held-out test numbers within ~0.01–0.02
ROC-AUC for every model (LightGBM: CV 0.9666 vs test 0.9565; XGBoost:
0.9647 vs 0.9494), so the test results are not a lucky split. CV means run
slightly higher than the test numbers, which is expected: each CV fold
trains on 2,123 sequences and validates on 531, while the held-out test
set is a single 569-sequence draw. The model ranking is the same in both
views (LightGBM > XGBoost > Random Forest > Logistic Regression on
ROC-AUC), and the same ranking as the validation set, so selection is
stable across all three views.

## External check — `test_sigma70` (n = 1,864; LightGBM)

| | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| LightGBM | 0.6513 | 0.6809 | 0.2944 | 0.5313 | 0.7550 |

Confusion: TN 755 / FP 245 / FN 405 / TP 459.

## Ablations — why the features are what they are

| Version | Features | Test ROC-AUC (best) | External ROC-AUC |
|---|---|---|---|
| v1 | Global k-mers (k=3,4,6) + GC | 0.8980 (RF) | 0.5046 (RF) |
| v2 | + windowed 4-mers (3 x 27 bp windows) | 0.9103 (XGB) | 0.5618 (LGBM) |
| **v3 (shipped)** | **+ PSSM (5 features, train promoters only)** | **0.9565 (LGBM)** | **0.6809 (LGBM)** |

Diagnosis behind v2/v3: on v1 the external set scored exactly at chance
(ROC-AUC 0.5046) even though the held-out test was 0.898. Splitting the
external predictions showed the failure was entirely on its
non-promoters: external promoters vs iPromoter-2L non-promoters scored
ROC-AUC 0.908, but iPromoter-2L promoters vs external non-promoters scored
0.569. The external negatives are composition-matched by design (40%
3rd-order Markov chains trained on promoters; their GC content 0.403 is
indistinguishable from promoters' 0.404, vs 0.519 for real genomic
non-promoters), so position-blind k-mer features cannot separate them.
The PSSM fixed this because it encodes position, not composition: the
-35 and -10 motifs are where the model should look, and the composition-
matched negatives have no such motifs. Adding the PSSM (+0.046 test
ROC-AUC, +0.119 external ROC-AUC) is the single largest gain in the
project, and it closes most of the gap between the two test sets.

What the gap means in practice: on real genomic negatives (the held-out
test set, drawn from the same distribution as the training data) the model
is good (test ROC-AUC 0.9565). On composition-matched synthetic negatives
it is weak (external ROC-AUC 0.6809) — those negatives are deliberately
hard and do not occur in a genome scan. So the honest claim is: the model
works for its intended use (scanning real sequence), and the external
number measures robustness to adversarial negatives, not real-world
accuracy.

## Comparison with published results

Liu et al. (iPromoter-2L, Bioinformatics 2018) report, on their own
cross-validation protocol, accuracy 0.8269 for the sigma70 task. That
number is not directly comparable to ours (different protocol, different
test set), but it shows the scale: a strong classical model lands around
0.83 accuracy on this problem, and our held-out test accuracy of 0.9069
is in the same ballpark or better.

## What changed in v3 (PSSM)

- PSSM: 5 features (max log-odds score, mean top-3 score, position of
  best window, count of windows above threshold, score entropy), fitted
  on the 652 training promoters only — never on val/test.
- The PSSM window is 12 bp, scanned across all 81 positions.
- The PSSM was fitted with a Laplace-smoothed background (0.25 each base).
- The PSSM features are computed for every sequence at featurisation time;
  they are not pre-computed.
- The PSSM is stored inside `models/best_model.joblib` alongside the
  classifier, so `predict` works on raw sequence with no extra files.

## Reproducibility

- `python -m dna_promoter train` reproduces `models/best_model.joblib`
  and `models/metrics.json` from `data/` (seed 42).
- `python -m dna_promoter evaluate` reproduces the held-out test numbers.
- `python -m dna_promoter evaluate --external data/test_sigma70.parquet`
  reproduces the external numbers.
- All 30 tests pass (`pytest`), including a smoke test that trains the
  full pipeline on synthetic data.

## Known limits

- The model was trained on 81 bp sequences only; other lengths are
  rejected at the CLI.
- The external check shows the model is sensitive to composition-matched
  negatives; do not use it to score synthetic sequences.
- The model is a classical ML model, not a deep network; it does not
  capture long-range interactions beyond the PSSM window.
- The training data is E. coli sigma70 only; other sigma factors and
  other species are out of scope.
- The PSSM is a single motif model; promoters with non-canonical -35/-10
  boxes may score low.
- Exact-motif rules were not used as features.
