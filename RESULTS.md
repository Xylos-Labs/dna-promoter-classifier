# Results

All numbers below were measured by running the code in this repo on CPU.
Nothing here is estimated or copied from another paper's tables, except
where a published baseline is explicitly quoted for comparison.

## Environment

- Python 3.12.3, 4 CPU cores, no GPU.
- scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, numpy 2.5.5,
  pandas 3.1.1, joblib 1.6.0, scipy 1.18.1 (full pins: `requirements.txt`).
- Full training run (all 4 models + 5-fold CV + LightGBM grid search):
  **229.3 s wall-clock**; per-model fit times: logreg 3.0 s, random forest
  6.9 s, xgboost 12.1 s, lightgbm 4.6 s; the 5-fold CV pass adds 137.0 s
  and the 12-config grid search adds 52.2 s.
- Reproduce with `python -m dna_promoter train` (seed 42, fixed splits).

## Data and protocol

- Primary data: iPromoter-2L, 1,694 sigma70 + 2,860 non-promoter (81 bp).
- Decontamination: 762 promoters overlapping the external `test_sigma70`
  set removed before splitting. Training pool: 932 + 2,860 = 3,792.
- Split: stratified 70/15/15, seed 42 → train 2,654 (652 pos), val 569
  (140 pos), test 569 (140 pos). The test set was never used for model
  selection; selection used the validation set only (best ROC-AUC).
- PSSM fitted on the 652 training promoters only.
- Shipped model: `models/best_model.joblib` (LightGBM + fitted PSSM, 2.3 MB);
  full per-model numbers: `models/metrics.json`.

## Held-out test set (n = 569) — final model (v3)

| Model | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity | Confusion (TN/FP/FN/TP) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8787 | 0.9293 | 0.6679 | 0.7286 | 0.9277 | 398/31/38/102 |
| Random Forest | 0.8858 | 0.9448 | 0.6743 | 0.6071 | 0.9767 | 419/10/55/85 |
| XGBoost | 0.9139 | 0.9494 | 0.7602 | 0.7571 | 0.9650 | 414/15/34/106 |
| **LightGBM (selected on val ROC-AUC 0.9691; tuned, 63 leaves)** | **0.9121** | **0.9545** | **0.7545** | 0.7429 | 0.9674 | 415/14/36/104 |

Note the selection detail: LightGBM won on the validation set
(ROC-AUC 0.9691 vs XGBoost 0.9654), so it is the shipped model even though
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
ROC-AUC for every model (LightGBM: CV 0.9666 vs test 0.9545; XGBoost:
0.9647 vs 0.9494), so the test results are not a lucky split. CV means run
slightly higher than the test numbers, which is expected: each CV fold
trains on 2,123 sequences and validates on 531, while the held-out test
set is a single 569-sequence draw. The model ranking is the same in both
views (LightGBM > XGBoost > Random Forest > Logistic Regression on
ROC-AUC), and the same ranking as the validation set, so selection is
stable across all three views.

## LightGBM hyperparameter grid search (Day 7)

Small grid (12 configs: num_leaves {15, 31, 63} x learning rate
{0.03, 0.05} x min_child_samples {20, 40}), each fitted on the training
split and scored on the validation split only (n = 569). The grid contains
the shipped baseline (31 leaves, lr 0.05, min_child_samples 20), so the
search can only match or beat it on validation. Full numbers in
`models/metrics.json` under `hyperparameter_search`.

| num_leaves | lr | min_child_samples | Val accuracy | Val ROC-AUC | Val MCC |
|---|---|---|---|---|---|
| 15 | 0.03 | 20 | 0.9262 | 0.9676 | 0.8001 |
| 15 | 0.03 | 40 | 0.9227 | 0.9668 | 0.7906 |
| 15 | 0.05 | 20 | 0.9209 | 0.9672 | 0.7854 |
| 15 | 0.05 | 40 | 0.9244 | 0.9650 | 0.7979 |
| 31 | 0.03 | 20 | 0.9244 | 0.9677 | 0.7949 |
| 31 | 0.03 | 40 | 0.9262 | 0.9659 | 0.7993 |
| **31 (baseline)** | **0.05** | **20** | **0.9262** | **0.9682** | **0.7993** |
| 31 | 0.05 | 40 | 0.9192 | 0.9666 | 0.7811 |
| 63 | 0.03 | 20 | 0.9297 | 0.9678 | 0.8081 |
| 63 | 0.03 | 40 | 0.9297 | 0.9672 | 0.8088 |
| **63 (adopted)** | **0.05** | **20** | **0.9279** | **0.9691** | **0.8037** |
| 63 | 0.05 | 40 | 0.9279 | 0.9690 | 0.8045 |

The honest read: the gain is marginal. The best config beats the baseline
on validation by only +0.0009 ROC-AUC (0.9691 vs 0.9682), well within
split noise, and the whole grid spans just 0.0041 ROC-AUC. The tuned model
was adopted because the repo selects on validation, and it did win there,
but its held-out test ROC-AUC is slightly *lower* than the baseline's
(0.9545 vs 0.9565) while accuracy and MCC are slightly higher (0.9121 vs
0.9069; 0.7545 vs 0.7409). The external `test_sigma70` numbers are
essentially unchanged (ROC-AUC 0.6784 vs 0.6809). So tuning did not move
the needle; the baseline was already near the ceiling for these features.
The tuned model is also bigger (2.3 MB vs 1.3 MB: 63 leaves, 300 trees),
which is why the pre-commit large-file limit was raised to 3 MB. No wider
search was run: with a 0.004 ROC-AUC spread across the grid, a larger
search would mostly be fitting validation noise.

## External check — `test_sigma70` (n = 1,864; LightGBM)

| | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| LightGBM | 0.6513 | 0.6784 | 0.2946 | 0.5139 | 0.7700 |

Confusion: TN 770 / FP 230 / FN 420 / TP 444.

## Ablations — why the features are what they are

| Version | Features | Test ROC-AUC (best) | External ROC-AUC |
|---|---|---|---|
| v1 | Global k-mers (k=3,4,6) + GC | 0.8980 (RF) | 0.5046 (RF) |
| v2 | + windowed 4-mers (3 x 27 bp windows) | 0.9103 (XGB) | 0.5618 (LGBM) |
| **v3 (shipped)** | **+ PSSM (5 features, train promoters only)** | **0.9545 (LGBM)** | **0.6784 (LGBM)** |

Diagnosis behind v2/v3: on v1 the external set scored exactly at chance
(ROC-AUC 0.5046) even though the held-out test was 0.898. Splitting the
external predictions showed the failure was entirely on its
non-promoters: external promoters vs iPromoter-2L non-promoters scored
ROC-AUC 0.908, but iPromoter-2L promoters vs external non-promoters scored
0.569. The external negatives are composition-matched by design (40%
3rd-order Markov chains trained on promoters; their GC content 0.403 is
indistinguishable from promoters' 0.404, vs 0.519 for real genomic
non-promoters), so position-blind k-mer features cannot separate them.
Positional features (windowed k-mers, then the PSSM) recover real signal:
external ROC-AUC 0.505 → 0.562 → 0.678, and test ROC-AUC 0.898 → 0.955.

## Comparison with published baselines (read carefully)

- **iPromoter-2L (Liu et al. 2018)** reported 81.68% accuracy / MCC 0.6343
  for the original predictor and 84.98% / MCC 0.6998 for iPromoter-2L2.0,
  both by 5-fold cross-validation on the full benchmark (1,694 + 2,860).
  Our numbers are on a held-out test split of the decontaminated subset
  (932 + 2,860), so they are **not directly comparable** — but they are in
  the same range or better (LightGBM 90.7% accuracy / MCC 0.741).
- **BACPRO-ML (Rasyak & Pardamean)** reported 83.8% accuracy,
  0.9138 ROC-AUC, 82.2% sensitivity on the same 1,864-sequence
  `test_sigma70` set. Our LightGBM reaches 65.1% / 0.6784 / 51.4% on that
  set — **we do not beat BACPRO-ML there**. BACPRO-ML uses RegulonDB-derived
  position-specific scoring matrices plus promoter geometry features and a
  stacking ensemble trained on a larger promoter collection; our PSSM is
  fitted on only 652 training promoters. Closing that gap (larger PSSM
  training set, richer positional features) is the obvious next step, and
  is recorded as future work rather than claimed as done.

## What was not run

- No GPU was available or used; everything is CPU.
- No full-genome scanning evaluation; results are per-81-bp-window only.
- The 2.0% of exact canonical motifs (TTGACA in the -35 window: 2.5% of
  promoters; TATAAT in the -10 window: 6.1%) shows real promoters are
  mostly degenerate — exact-motif rules were not used as features.
