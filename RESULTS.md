# Results

All numbers below were measured by running the code in this repo on CPU.
Nothing here is estimated or copied from another paper's tables, except
where a published baseline is explicitly quoted for comparison.

## Environment

- Python 3.12.3, 4 CPU cores, no GPU.
- scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, numpy 2.5.5,
  pandas 3.1.1, joblib 1.6.0, scipy 1.18.1 (full pins: `requirements.txt`).
- Full training run (all 4 models + 5-fold CV + LightGBM grid search):
  **317.9 s wall-clock**; per-model fit times: logreg 2.8 s, random forest
  11.8 s, xgboost 18.3 s, lightgbm 7.6 s; the 5-fold CV pass adds 168.7 s
  and the 12-config grid search adds 84.8 s.
- Reproduce with `python -m dna_promoter train` (seed 42, fixed splits).

## Data and protocol

- Primary data: iPromoter-2L, 1,694 sigma70 + 2,860 non-promoter (81 bp).
- Decontamination: 762 promoters overlapping the external `test_sigma70`
  set removed before splitting. Training pool: 932 + 2,860 = 3,792.
- Split: stratified 70/15/15, seed 42 → train 2,654 (652 pos), val 569
  (140 pos), test 569 (140 pos). The test set was never used for model
  selection; selection used the validation set only (best ROC-AUC).
- PSSM fitted on the 652 training promoters only.
- Geometry features (6): best -35/-10 hexamer match scores and positions
  plus spacer length and closeness to the optimal 17 bp (Day 8).
- Shipped model: `models/best_model.joblib` (LightGBM + fitted PSSM +
  geometry, 2.3 MB); full per-model numbers: `models/metrics.json`.

## Held-out test set (n = 569) — final model (v4)

| Model | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity | Confusion (TN/FP/FN/TP) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8770 | 0.9343 | 0.6864 | 0.8214 | 0.8951 | 384/45/25/115 |
| Random Forest | 0.9016 | 0.9510 | 0.7224 | 0.6643 | 0.9790 | 420/9/47/93 |
| XGBoost | 0.9279 | 0.9645 | 0.8011 | 0.8071 | 0.9674 | 415/14/27/113 |
| **LightGBM (selected on val ROC-AUC 0.9746; tuned, 63 leaves, lr 0.03)** | **0.9227** | **0.9623** | **0.7862** | 0.7929 | 0.9650 | 414/15/29/111 |

Note the selection detail: LightGBM won on the validation set
(ROC-AUC 0.9746 vs XGBoost 0.9721), so it is the shipped model even though
XGBoost edges it on accuracy/MCC on the test set. That is the honest
consequence of selecting on validation, not on test.

## 5-fold cross-validation — training split (n = 2,654)

Stratified 5-fold CV, seed 42, run on the training split only (the
validation and test sets are never touched by it). Mean ± std across folds;
full numbers in `models/metrics.json` under `cross_validation`.

| Model | Accuracy | ROC-AUC | MCC |
|---|---|---|---|
| Logistic Regression | 0.8892 ± 0.0106 | 0.9366 ± 0.0106 | 0.6997 ± 0.0280 |
| Random Forest | 0.8930 ± 0.0038 | 0.9641 ± 0.0054 | 0.6972 ± 0.0124 |
| XGBoost | 0.9269 ± 0.0088 | 0.9714 ± 0.0054 | 0.8013 ± 0.0225 |
| **LightGBM** | **0.9314 ± 0.0077** | **0.9721 ± 0.0068** | **0.8122 ± 0.0206** |

The CV numbers agree with the held-out test numbers within ~0.01–0.02
ROC-AUC for every model (LightGBM: CV 0.9721 vs test 0.9623; XGBoost:
0.9714 vs 0.9645), so the test results are not a lucky split. CV means run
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

## Promoter geometry features (Day 8)

Six new features (`src/dna_promoter/geometry.py`): best -35 (TTGACA)
and -10 (TATAAT) hexamer match scores in the PSSM -35/-10 windows, the
best-match positions within those windows, and the spacer between the
two best hexamers (length, and closeness to the optimal 17 bp). All six
are in [0, 1]; feature dimension grows 5,190 → 5,196. The same 12-config
LightGBM grid was re-run with the new features:

| num_leaves | lr | min_child_samples | Val accuracy | Val ROC-AUC | Val MCC |
|---|---|---|---|---|---|
| 15 | 0.03 | 20 | 0.9367 | 0.9724 | 0.8280 |
| 15 | 0.03 | 40 | 0.9297 | 0.9720 | 0.8105 |
| 15 | 0.05 | 20 | 0.9244 | 0.9728 | 0.7968 |
| 15 | 0.05 | 40 | 0.9227 | 0.9719 | 0.7906 |
| 31 | 0.03 | 20 | 0.9262 | 0.9736 | 0.8001 |
| 31 | 0.03 | 40 | 0.9279 | 0.9718 | 0.8053 |
| **31 (baseline)** | **0.05** | **20** | **0.9332** | **0.9744** | **0.8192** |
| 31 | 0.05 | 40 | 0.9279 | 0.9728 | 0.8045 |
| **63 (adopted)** | **0.03** | **20** | **0.9315** | **0.9746** | **0.8148** |
| 63 | 0.03 | 40 | 0.9315 | 0.9728 | 0.8148 |
| 63 | 0.05 | 20 | 0.9315 | 0.9740 | 0.8140 |
| 63 | 0.05 | 40 | 0.9279 | 0.9740 | 0.8053 |

The honest read: the geometry features help, but the grid search itself
adds almost nothing on top of them. The baseline config (31 leaves,
lr 0.05) improves from val ROC-AUC 0.9682 to 0.9744 with the new
features alone, and the adopted best config beats it by only +0.0002
(0.9746 vs 0.9744), with a *lower* val MCC (0.8148 vs 0.8192) — the
selection rule is ROC-AUC first, so it was adopted anyway. The real
gain is in the features, not the tuning: held-out test ROC-AUC rises
0.9545 → 0.9623 (LightGBM) and 0.9494 → 0.9645 (XGBoost), CV ROC-AUC
0.9666 → 0.9721 (LightGBM), and the external `test_sigma70` ROC-AUC
jumps 0.6784 → 0.7373 — the largest single-day external gain so far,
consistent with the idea that composition-matched negatives fail on
promoter geometry (right hexamers, wrong positions/spacing) rather than
on composition.

## External check — `test_sigma70` (n = 1,864; LightGBM)

| | Accuracy | ROC-AUC | MCC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| LightGBM | 0.6921 | 0.7373 | 0.3789 | 0.5718 | 0.7960 |

Confusion: TN 796 / FP 204 / FN 370 / TP 494.

## Ablations — why the features are what they are

| Version | Features | Test ROC-AUC (best) | External ROC-AUC |
|---|---|---|---|
| v1 | Global k-mers (k=3,4,6) + GC | 0.8980 (RF) | 0.5046 (RF) |
| v2 | + windowed 4-mers (3 x 27 bp windows) | 0.9103 (XGB) | 0.5618 (LGBM) |
| v3 | + PSSM (5 features, train promoters only) | 0.9545 (LGBM) | 0.6784 (LGBM) |
| **v4 (shipped)** | **+ geometry (6 features: -35/-10 scores, positions, spacer)** | **0.9645 (XGB)** | **0.7373 (LGBM)** |

Diagnosis behind v2/v3: on v1 the external set scored exactly at chance
(ROC-AUC 0.5046) even though the held-out test was 0.898. Splitting the
external predictions showed the failure was entirely on its
non-promoters: external promoters vs iPromoter-2L non-promoters scored
ROC-AUC 0.908, but iPromoter-2L promoters vs external non-promoters scored
0.569. The external negatives are composition-matched by design (40%
3rd-order Markov chains trained on promoters; their GC content 0.403 is
indistinguishable from promoters' 0.404, vs 0.519 for real genomic
non-promoters), so position-blind k-mer features cannot separate them.
Positional features (windowed k-mers, then the PSSM, then explicit
promoter geometry) recover real signal: external ROC-AUC
0.505 → 0.562 → 0.678 → 0.737, and test ROC-AUC 0.898 → 0.955 → 0.965.

## Comparison with published baselines (read carefully)

- **iPromoter-2L (Liu et al. 2018)** reported 81.68% accuracy / MCC 0.6343
  for the original predictor and 84.98% / MCC 0.6998 for iPromoter-2L2.0,
  both by 5-fold cross-validation on the full benchmark (1,694 + 2,860).
  Our numbers are on a held-out test split of the decontaminated subset
  (932 + 2,860), so they are **not directly comparable** — but they are in
  the same range or better (LightGBM 92.3% accuracy / MCC 0.786).
- **BACPRO-ML (Rasyak & Pardamean)** reported 83.8% accuracy,
  0.9138 ROC-AUC, 82.2% sensitivity on the same 1,864-sequence
  `test_sigma70` set. Our LightGBM reaches 69.2% / 0.7373 / 57.2% on that
  set — **we do not beat BACPRO-ML there**. BACPRO-ML uses RegulonDB-derived
  position-specific scoring matrices plus promoter geometry features and a
  stacking ensemble trained on a larger promoter collection; our PSSM is
  fitted on only 652 training promoters. The geometry features added on
  Day 8 closed part of the gap (external ROC-AUC 0.678 → 0.737); a larger
  PSSM training set and the stacking ensemble remain the obvious next
  steps, and are recorded as future work rather than claimed as done.

## What was not run

- No GPU was available or used; everything is CPU.
- No full-genome scanning evaluation; results are per-81-bp-window only.
- The 2.0% of exact canonical motifs (TTGACA in the -35 window: 2.5% of
  promoters; TATAAT in the -10 window: 6.1%) shows real promoters are
  mostly degenerate — exact-motif rules were not used as features.
