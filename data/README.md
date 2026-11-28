# data/

- `ipromoter2l.csv` — parsed iPromoter-2L benchmark: 4,554 rows
  (1,694 sigma70 promoters, label 1; 2,860 non-promoters, label 0),
  81 bp each. Rebuild with `scripts/download_parse_ipromoter2l.py`.
  Supplementary material of Liu et al. 2018, redistributed for
  non-commercial research with citation; no explicit open licence
  statement was found — see DATA_SOURCES.md.
- `test_sigma70.parquet` — Hugging Face `neuralbioinfo/bacterial_promoters`
  `test_sigma70` split: 1,864 rows (864 promoters, 1,000 non-promoters),
  81 bp. Licence: **CC BY-NC 4.0** (non-commercial, attribution).
