# Test-V2 Blind Held-Out Package (`v6.9`, 25 comments)

A second, independent held-out test set that will sit alongside the untouched frozen [Test-V1 (`n = 92`)](../real_reddit_labeled_v1/master_labeled_v1.csv). It shrinks evaluation confidence intervals and covers communities that Test-V1 barely includes (`r/CATpreparation`, `r/IPMATtards`, IIM-specific, and regional subreddits).

## What to annotate

Open [test_v2_blind_25.xlsx](test_v2_blind_25.xlsx) → sheet `02_Annotation_Sheet`, rows 2–26. It is a copy of the standard `RCI_Manual_Annotation_Template.xlsx`, so the dropdowns, the `emotions`/`issues` picker formulas, and the `row_validation_status` checks all work as usual. Columns A–P are pre-filled; you fill Q–AF the normal way and set `review_status` to `labeled` (or `uncertain`/`abstain` with a reason).

**Please annotate blind:** don't look up model predictions or earlier batches while labelling these rows.

## How it was sampled

| Property | Value |
|---|---|
| Source | `corpus_v6_5` `test_pool` threads only (`0` DAPT-pretraining or training overlap) |
| Exclusions | Frozen Test-V1 threads, V1 `trainval`, all V6.9 human batches (incl. quarantined rows), V6.5 blind-185 package |
| Threads | 25 distinct threads, 1 comment each |
| Subreddits | `CATpreparation 8`, `IPMATtards 6`, `MBAIndia 4`, `IIMCATPreparation 2`, `IIMCalcutta 2`, `CATPrep 1`, `Indian_Academia 1`, `Bhubaneswar 1` |
| Languages | `en 17`, `hi-en 7`, `bn-en 1` (8 code-mixed) |
| Ordering | Salted SHA-256 of IDs (not engagement score), row order shuffled; fully reproducible |
| Labels | Blank; no model predictions copied |

Rebuild deterministically with `python backend/build_test_v2_blind_package.py`. Details are in [test_v2_manifest.json](test_v2_manifest.json).

## Evaluation plan after annotation

- Test-V1 (`n = 92`) is reported unchanged, so every past result stays comparable.
- Test-V1+V2 combines the 92 frozen comments, the 32 already-labeled `test_pool` rows that intake quarantined out of training, and these 25 → **`n = 149`**, giving **`875 : 149 ≈ 5.87 : 1`**.
