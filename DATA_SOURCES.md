# Data sources

## Primary dataset — iPromoter-2L benchmark (used for training/validation/test)

- **What:** *E. coli* sigma70 promoter vs non-promoter binary classification.
  1,694 sigma70 promoter sequences + 2,860 non-promoter sequences, each
  81 bp, in the [-60, +20] frame around the transcription start site
  (TSS verified at index 60 in all 1,694 promoters). Within each subset no
  two sequences share >= 80% pairwise identity (per the paper).
- **Source:** Liu et al., "iPromoter-2L: a two-layer predictor for
  identifying promoters and their types by multi-window-based PseKNC",
  *Bioinformatics* 34(1):33–40 (2018), doi:10.1093/bioinformatics/btx579.
- **Downloaded from:** Supplementary Information S1 (DOCX),
  http://bliulab.net/iPromoter-2L/static/download/Supp-S1.docx
  (linked from http://bliulab.net/iPromoter-2L/data/), retrieved 2026-11-28.
  The file parsed cleanly: 5,720 records, counts per subset exactly as
  published (sigma24 484, sigma28 134, sigma32 291, sigma38 163,
  sigma54 94, sigma70 1,694, non-promoter 2,860), all 81 bp, ACGT only,
  no duplicates within any subset.
- **Local file:** `data/ipromoter2l.csv` (4,554 rows: sequence, label,
  subset), rebuilt reproducibly with
  `scripts/download_parse_ipromoter2l.py` (asserts the published counts
  and the 81 bp length; fails loudly if the source changes).
- **Licence / reuse:** the benchmark is supplied as supplementary material
  of the Liu et al. paper for research use. No explicit open licence
  statement was found on the supplement; the data are redistributed here
  for non-commercial research with full citation, as is standard for this
  benchmark. If a rights holder objects, the file will be removed and the
  rebuild script remains the supported path.

## External test set — bacterial_promoters `test_sigma70` (independent check)

- **What:** 1,864 sequences, 81 bp: 864 *E. coli* sigma70 promoters +
  1,000 non-promoters. Non-promoters are a deliberate mixture (per the
  dataset card): ~40% coding sequences, ~40% 3rd-order Markov chains
  trained to mirror promoter composition, ~20% pure random sequences.
  This is the set BACPRO-ML was evaluated on (see RESULTS.md).
- **Source:** https://huggingface.co/datasets/neuralbioinfo/bacterial_promoters
  (`test_sigma70` split), from Ligeti et al., "ProkBERT family: genomic
  language models", *Frontiers in Microbiology* 14 (2024),
  doi:10.3389/fmicb.2023.1331233. Retrieved 2026-11-28 via the Hugging
  Face parquet API (public, ungated).
- **Local file:** `data/test_sigma70.parquet` (93 KB).
- **Licence:** CC BY-NC 4.0 (non-commercial, attribution). The file is
  distributed under that licence; see `data/README.md`.

## Overlap found and handled (decontamination)

762 of the 864 promoters in `test_sigma70` (88%) are exact duplicates of
iPromoter-2L sigma70 sequences, and 0 overlap the non-promoters. To keep
`test_sigma70` a fair external check, those 762 sequences were removed
from the iPromoter-2L data *before* splitting. Training pool after
decontamination: **932 promoters + 2,860 non-promoters = 3,792**.
The overlap was measured, not assumed; see `RESULTS.md`.

## Datasets considered but not used

- **BACPRO-ML dataset:** no public download found (only a paper /
  Instagram summary); the 1,864-sequence figure it reports matches the
  `test_sigma70` split used here as the external check.
- **UCI Molecular Biology (Promoter Gene Sequences):** CC BY 4.0, but only
  106 sequences of 57 bp — too small.
- **The "3,382 paired sequences" set** cited in the Prompt paper
  (ResearchSquare rs-3836788) is the same underlying RegulonDB-derived
  E. coli collection as iPromoter-2L (741-promoter lineage); no separate
  public download was found, so iPromoter-2L was used directly.
