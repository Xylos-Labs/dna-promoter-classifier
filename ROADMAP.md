# Roadmap

Planned work for `dna-promoter-classifier`, in order. Items are done one at a
time on `main`, each pushed only after the test suite passes.

## Done

- v0.1.0 (2026-11-28): CPU-only classifier (LightGBM shipped) on iPromoter-2L,
  held-out test accuracy 90.7%, ROC-AUC 0.957. Repo, Hugging Face model and
  dataset published.

## Next

### Repo hygiene and CI
- [x] CONTRIBUTING.md, code of conduct, security policy, issue/PR templates.
- [x] GitHub Actions CI running pytest on every push and pull request.
- [x] Code coverage reporting and a coverage badge.
- [x] Ruff lint config, with lint in CI.
- [x] Type hints on public functions, with a mypy check in CI.
- [x] Pre-commit config and editorconfig, with a pre-commit step in CI.

### Model quality
- [x] 5-fold cross-validation reporting alongside the held-out test numbers.
- [x] Small LightGBM hyperparameter grid search, with results recorded.
- [ ] Promoter geometry features (-35/-10 element scores, spacer features).
- [ ] Larger PSSM training set (RegulonDB-derived, if openly available).
- [ ] Probability calibration and a reliability check.
- [ ] Stacking ensemble (LightGBM + XGBoost + Random Forest), with comparison.
- [ ] Feature-importance report and plot.

### Evaluation depth
- [ ] Error analysis: which sequences fail, and what motifs they carry.
- [ ] Precision-recall curves and an F1-optimal threshold.
- [ ] Bootstrap confidence intervals for accuracy / ROC-AUC / MCC.
- [ ] Benchmark table vs iPromoter-2L reported numbers (same-protocol caveats stated).
- [ ] Second external-set evaluation (public data, licence stated).
- [ ] Sensitivity analysis: performance vs GC content and vs position in the window.
- [ ] Ablation update with the new features.

### Packaging and usability
- [ ] CHANGELOG.md, versioned releases.
- [ ] CLI batch predict from a FASTA file.
- [ ] Sliding-window promoter scan over a longer genome fragment.
- [ ] JSON output option for the CLI.
- [ ] Quickstart notebook.
- [ ] Inference-time benchmark (sequences/second on CPU).

### Release
- [ ] Model card refresh with the new results.
- [ ] Re-publish the improved model to Hugging Face.
- [ ] v0.2.0 release with a changelog.

## Known gaps (honest)

- On the independent `test_sigma70` set the shipped model scores 65.1% accuracy /
  0.681 ROC-AUC, below BACPRO-ML's reported 83.8% / 0.914 on the same set.
  Closing that gap (larger PSSM training set, richer positional features) is the
  main modelling goal above.
