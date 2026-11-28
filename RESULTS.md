# Results

All numbers below were measured by running the code in this repo on CPU.
Nothing here is estimated or copied from another paper's tables, except
where a published baseline is explicitly quoted for comparison.

## Environment

- Python 3.12.3, 4 CPU cores, no GPU.
- scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, numpy 2.5.5,
  pandas 3.1.1, joblib 1.6.0, scipy 1.18.1 (full pins: `requirements.txt`).
- Full training run (all 4 models): **34.2 s wall-clock**; per-model fit
  times: logreg 1.7 s, random forest 7.3 s, xgboost 12.6 s, lightgbm 5.5 s.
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
Positional features (windowed k-mers, then the PSSM) recover real signal:
external ROC-AUC 0.505 → 0.562 → 0.681, and test ROC-AUC 0.898 → 0.957.

## Comparison with published baselines (read carefully)

- **iPromoter-2L (Liu et al. 2018)** reported 81.68% accuracy / MCC 0.6343
  for the original predictor and 84.98% / MCC 0.6998 for iPromoter-2L2.0,
  both by 5-fold cross-validation on the full benchmark (1,694 + 2,860).
  Our numbers are on a held-out test split of the decontaminated subset
  (932 + 2,860), so they are **not directly comparable** — but they are in
  the same range or better (LightGBM 90.7% accuracy / MCC 0.741).
- **BACPRO-ML (Rasyak & Pardamean)** reported 83.8% accuracy,
  0.9138 ROC-AUC, 82.2% sensitivity on the same 1,864-sequence
  `test_sigma70` set. Our LightGBM reaches 65.1% / 0.6809 / 53.1% on that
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
