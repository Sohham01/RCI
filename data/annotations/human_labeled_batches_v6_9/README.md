# Human-Reviewed Annotation Batches (`v6.9` Incremental Intake)

Cumulative, zero-PII human-annotated and human-verified Reddit comment batches (`batch_001`–`batch_007`) collected via `RCI_Manual_Annotation_Template.xlsx` to expand supervised training coverage without modifying the immutable production benchmark in [real_reddit_labeled_v1](../real_reddit_labeled_v1/master_labeled_v1.csv).

## Current Cumulative Progress

| Metric | Count |
|---|---:|
| **Baseline V1 `trainval`** (`real_reddit_labeled_v1`) | `367` comments (`163` threads) |
| **Added V6.9 Leak-Free Labeled (`batch_001`–`batch_007`)** | **`508` comments (`291` threads)** *(`483` real/manual + `25` `batch_005` template rows)* |
| **Combined Leak-Free `trainval` Pool** | **`875` comments (`399` threads)** |
| **Untouched Frozen V1 Held-Out Test** | `92` comments (`37` threads) |
| **Current Supervised `trainval : test` Ratio** | **`9.51 : 1` (`875 : 92`)** — surpasses `6.00 : 1` (`552 : 92`) target by **`+323` comments** |
| **Adjudication Queue (`abstain` / `uncertain`)** | `36` comments (`21` `abstain`, `15` `uncertain`) in [adjudication_queue.csv](canonical_tasks/adjudication_queue.csv) |
| **Quarantined Split Overlaps** (`quarantined_rows.csv`) | `105` comments (`37` V1 frozen test, `32` V6.5 `test_pool`, `36` V1 `trainval` duplicates) |

## Appending Future Batches

Pass one or more `.xlsx` workbooks or `.csv` exports to [ingest_human_annotation_batches.py](../../../backend/ingest_human_annotation_batches.py):

```powershell
D:\AI_Project\backend\.venv\Scripts\python.exe backend/ingest_human_annotation_batches.py `
  --inputs batch_008=path\to\RCI_Batch_8.xlsx
```

The intake pipeline automatically:
1. Skips template sheets (`01_Instructions_&_Rubric`, `03_Worked_Examples`, `04_QA_Dashboard`, `05_Taxonomy_Lists`) and worked-example `ex-*` rows.
2. Reconciles 30-column and 32-column workbook variants, converts Excel serial timestamps to ISO-8601 UTC, normalizes subreddit names and language tags, and materializes empty `emotions` / `issues` formula cells from `emotion_1..3` / `issue_1..3`.
3. Matches incoming threads against tracked corpora via both full titles and URL-slug-reconstructed titles + comment body intersections, then maps raw `t3_`/`t1_` or bare base36 Reddit IDs and personal reviewer names via salted SHA-256 digests in [id_registry.json](id_registry.json) to opaque surrogates (`post_hb_XXXX`, `cmt_hb_XXXXX`, `human_reviewer_XX`).
4. Quarantines any overlap with the `37` frozen V1 test threads (`n = 92`), `261` held-out `corpus_v6_5` `test_pool` threads, or existing V1 `trainval` duplicates (`quarantined_rows.csv`), deduplicates exact re-uploads and intra-thread double-posts idempotently, and routes multi-reviewer overlaps to `iaa_overlap_pairs.csv`.
5. Validates all `train_pool_eligible` rows through [validate_pilot_annotations.py](../../../backend/validate_pilot_annotations.py) and regenerates:
   - [unified_human_review.csv](unified_human_review.csv) — full 34-column normalized review table (`544` rows: `508` labeled + `36` adjudication)
   - [master_human_labeled_v6_9.csv](master_human_labeled_v6_9.csv) — 12-column schema compatible with `master_labeled_v1.csv` (`508` labeled rows)
   - [thread_context_v6_9.csv](thread_context_v6_9.csv) — parent-reply context (`parent_text`, `parent_comment_id`, language/script metadata) for `parent_pair` models
   - [canonical_tasks/](canonical_tasks/sentiment.csv) — validated `sentiment.csv`, `emotion.csv`, `issue.csv`, `response.csv`, `solution.csv`, and `adjudication_queue.csv`
   - [quarantined_rows.csv](quarantined_rows.csv) & [intake_manifest.json](intake_manifest.json) — quarantined overlaps, batch provenance, class distributions, leakage checks, and `6:1` target progress
