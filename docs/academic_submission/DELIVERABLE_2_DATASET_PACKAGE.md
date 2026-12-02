# Deliverable 2 — Reddit Dataset Package, Data Dictionary & Provenance Governance

> **Document ID:** `RCI-V6.9-D2` · **Navigation:** [← Deliverable 1 (Video)](./DELIVERABLE_1_VIDEO_PACKAGE.md) · [Submission Index](./README.md) · [Deliverable 3 (Prototype) →](./DELIVERABLE_3_PROTOTYPE_GUIDE.md)  
> **Data Protection & Redistribution Notice:** No restricted, quarantined, or personally identifiable raw Reddit user records are bundled into public submission assets. All usernames are excluded, Reddit identifiers are pseudonymized (`post_XXXX`, `cmt_XXXXX`, `post_v6X_XXXX`, `post_hb_XXXX`), AutoMod/GIF noise is filtered transparently, and the four provenance authorization scopes are recorded separately below without inferring permission from ingestion.

---

## 1. Separated Four-Field Provenance Authorizations

| Provenance Field | Recorded Status | Governance Rationale |
|---|---|---|
| **`collection_authorization`** | `public_reddit_archive_read_only_anonymized_snapshot` | Collected via read-only public Arctic Shift archive snapshot of public IIM/MBA subreddits; zero live collection or private-subreddit scraping occurs at runtime. |
| **`research_use_authorization`** | `academic_non_commercial_research_analysis` | Authorized strictly for academic NLP research, error analysis, and student-community insight discovery. |
| **`model_training_authorization`** | `internal_research_benchmarking_and_dapt_evaluation_only` | Used strictly for internal DAPT pretraining (with all frozen-test, same-title, and `test_pool` threads strictly excluded) and supervised group-aware CV benchmarking; not licensed for commercial model redistribution. |
| **`public_redistribution_permission`** | `aggregated_metrics_and_anonymized_excerpts_only_no_usernames_or_restricted_records` | Public web studio and submission reports distribute only aggregated statistics, pseudonymized IDs, and brief anonymized research excerpts; zero raw usernames, PII, or restricted third-party dumps are redistributed. |

---

## 2. Two-Corpus Governance: Production Studio (`v6.1.0`) vs. Research Corpus (`V6.5`)

RCI separates the **pinned production Studio corpus** (which serves the live application) from the **expanded research corpus** (used strictly for zero-leakage offline experiments):

### 2.1 Production Studio Corpus (`data/live_corpus/corpus.json` · `v6.1.0`)
- **Volume:** **365 discussion threads** and **3,557 anonymized comments** (mean `9.75` comments/thread; `3,459` eligible non-AutoMod comments for topic discovery; `synthetic: false`).
- **Subreddit Distribution (`8` communities):**
  - `r/IIMSambalpurUG`: `211` threads (`57.8%`)
  - `r/MBAIndia`: `46` threads (`12.6%`)
  - `r/IIMCATPreparation`: `41` threads (`11.2%`)
  - `r/CATPrep`: `18` threads (`4.9%`)
  - `r/iim_CAT`: `18` threads (`4.9%`)
  - `r/CATStudyRoom`: `15` threads (`4.1%`)
  - `r/CATpreparation`: `12` threads (`3.3%`)
  - `r/Indian_Academia`: `4` threads (`1.1%`)

### 2.2 Expanded Research Corpus (`V6.3–V6.5` · Experiments Only)
Additive, deduplicated, zero-PII cohorts stored independently so `corpus.json` remains immutable:

| Cohort | Tracked File | Added Threads | Added Comments | Cumulative Threads | Cumulative Comments | Key Rebalancing Scope |
|---|---|---:|---:|---:|---:|---|
| **V6.1 Baseline** | `data/live_corpus/corpus.json` | `365` | `3,557` | `365` | `3,557` | Production Studio corpus (`8` subreddits) |
| **V6.3 Expansion** | `data/corpus_v6_3/new_unannotated_corpus_v6_3.json` | `+451` | `+4,013` | `816` | `7,570` | Broad MBA/CAT/Bengali/Odia coverage; cuts `IIMSambalpurUG` share `57.8% → 25.9%` |
| **V6.4 IIM Expansion** | `data/corpus_v6_4/new_iim_corpus_v6_4.json` | `+526` | `+9,108` | `1,342` | `16,678` | Adds `r/IPMATtards`, `r/IIMCalcutta`, `r/IIMLucknow`, `r/IIMMumbai`, etc. |
| **V6.5 `6:1` Corpus** | `data/corpus_v6_5/new_corpus_v6_5.json` | `+482` | `+8,482` | **`1,824`** | **`25,160`** | **`17` communities** (`r/CATpreparation` `619`, `r/MBAIndia` `283`, `r/IPMATtards` `282`, `r/IIMSambalpurUG` `211` = **`11.6%`**); thread-grouped `6:1` split (`1,563` `train_pool` : `261` `test_pool` = `5.99 : 1`, `0` overlap) in [corpus_split_6_1_manifest.json](../../data/corpus_v6_5/corpus_split_6_1_manifest.json) |

---

## 3. Dataset Schema & Data Dictionary

### 3.1 Post Record (`corpus.json -> posts[]`)

| Field | Type | Description |
|---|---|---|
| `reddit_id` | `string` | Pseudonymized thread identifier (`post_0001..0365`; research cohorts use `post_v63_XXXX`, `post_v64_XXXX`, `post_v65_XXXX`). |
| `title` | `string` | Anonymized original thread title (original text preserved). |
| `body` | `string` | Anonymized original selftext body (may be empty for title-only posts). |
| `subreddit` | `string` | Public subreddit name (without `r/` prefix). |
| `created_at` | `ISO-8601 string` | UTC timestamp of post creation. |
| `score` | `integer` | Public upvote score at snapshot time. |
| `num_comments` | `integer` | Number of included anonymized comments in thread. |
| `issue_key` / `issue_category` | `string` | Primary canonical issue domain key and title *(Studio `corpus.json` only; research cohorts keep `annotation_status: "unannotated"`)*. |
| `resolution_state` | `enum` | One of `reported_success`, `reported_pending`, `proposed_only`, `insufficient_evidence` *(Studio only)*. |
| `resolution_evidence_comment_id` | `string \| null` | Comment ID backing explicit outcome evidence, if present *(Studio only)*. |
| `comments` | `array<Comment>` | Nested list of anonymized comments preserving `parent_reddit_id`. |

### 3.2 Comment Record (`posts[].comments[]`)

| Field | Type | Description |
|---|---|---|
| `reddit_id` | `string` | Pseudonymized comment ID (`cmt_00001..03557`, `cmt_v63_XXXXX`, `cmt_v64_XXXXX`, `cmt_v65_XXXXX`). |
| `document_id` | `string` | Canonical cross-artifact join key (`comment-cmt_XXXXX` / `doc-cmt_XXXXX`). |
| `parent_reddit_id` | `string \| null` | Parent comment ID (or `null` for direct reply to OP), preserving full thread hierarchy. |
| `body` | `string` | Original unmodified anonymized comment text (never overwritten during normalization). |
| `created_at` | `ISO-8601 string` | UTC timestamp of comment creation. |
| `language` / `script` / `is_code_mixed` | `string / string / bool` | Output of `IndianRedditLID` separating language from Unicode script. |

---

## 4. Collection & Non-Destructive Preprocessing Summary

1. **PII & Noise Filtering:** Removed AutoModerator/bot boilerplate, GIF-only embeds, and `[deleted]` stubs prior to topic modeling (`3,557 → 3,459` topic-eligible comments in Studio); stripped usernames, emails, phone numbers, raw base36 Reddit IDs, and Reddit URLs while retaining `original_text` on every record.
2. **Language & Script Separation (`indian_reddit_lid.py`):** Distinguishes Latin vs. Devanagari/Bengali/Odia scripts, detects Romanized Indic lexical inventories (`hi-en`, `hi`, `bn-en`, `or-en`) with proper-noun guards (`Bodh Gaya`), segments multi-language spans (`78` comments with cross-sentence language switches in Studio), and explicitly abstains on numeric/emoji/terse utterances.
3. **Non-Destructive Normalization:** Separate normalized views (`normalize_romanized_indic`, `apply_informal_normalization`) track exact edits in `transformations` metadata without mutating `original_text`.

---

## 5. Language & Script Distributions (Reconciled to Tracked Corpora)

### 5.1 Production Studio Corpus (`data/live_corpus/corpus.json`, `n = 3,557` Comments)

| Language Label | Comments | Share | Notes |
|---|---:|---:|---|
| `en` (English) | `2,898` | `81.47%` | Dominant Latin-script English register |
| `und` (Abstained / Numeric / Emoji / Terse) | `319` | `8.97%` | Waitlist numbers, score dumps, emoji-only replies |
| `hi-en` (Hinglish / Code-Mixed) | `315` | `8.86%` | Latin (`314`) + Mixed Devanagari-Latin (`1`: `cmt_01610`) |
| `hi` (Pure Romanized Hindi) | `23` | `0.65%` | Latin-script Hindi |
| `or-en` (Roman-Odia + English) | `2` | `0.06%` | Latin-script Odia-English (`340` Hinglish & Indic total = `9.56%`) |
| Native `bn` / `or` script | `0` | `0.00%` | Documented Studio limitation (tested separately on synthetic diagnostic probes) |

### 5.2 Expanded Research Corpus (`V6.1 + V6.3 + V6.4 + V6.5`, `n = 25,160` Comments)

| Language Label | Comments | Share |
|---|---:|---:|
| `en` (English) | `21,103` | `83.88%` |
| `hi-en` (Hinglish) | `2,068` | `8.22%` |
| `und` (Undetermined / Terse) | `1,636` | `6.50%` |
| `hi` (Hindi) | `202` | `0.80%` |
| `bn-en` + `bn` (Bengali / Banglish) | `133` (`115` + `18`) | `0.53%` |
| `or-en` (Odia-English) | `18` | `0.07%` |

---

## 6. Annotation Guidelines, Canonical Taxonomies & Complete Labelled / Blind Inventory

### 6.1 Fixed Canonical Taxonomies (Never Altered)
- **Response Classification (6 classes, locked order):** `1. agreement`, `2. personal_experience`, `3. opinion`, `4. advice`, `5. solution`, `6. counterargument`.
- **Issue Classification (8 multi-label domains):** `academic_workload`, `administrative_communication`, `campus_infrastructure`, `curriculum_teaching`, `extracurriculars`, `financial_concerns`, `hostel_facilities`, `placements`.
- **Emotion Classification (6 multi-label classes):** `confidence`, `curiosity`, `frustration`, `gratitude`, `hope`, `stress`.
- **Sentiment (3 classes):** `negative`, `neutral`, `positive`.
- **Solution (binary):** `not_solution`, `solution`.
- **Resolution States (4 distinct states):** `reported_success`, `reported_pending`, `proposed_only`, `insufficient_evidence`.

### 6.2 Annotated & Blind Datasets Inventory (Strictly Separated by Governance Status)

| Dataset Artifact | Scope | Size | Status & Split / Separation Policy |
|---|---|---|---|
| `data/annotations/real_reddit_labeled_v1/` | **Track A Production Benchmark** | `459` real comments (`200` threads) | **In use (Production):** `367` `trainval` (5-fold `post_id`-grouped CV) + `92` **untouched frozen test** (`37` unseen threads); single curator, written rubric, `0` synthetic rows. |
| `data/annotations/real_reddit_labeled_v2/` | Track B V2 expansion | `248` added (`707` combined) | **Archived & Blocked:** 50-item blind agreement audit passed `0/5` gates ($\kappa \in [0.26, 0.46]$; [V5_HUMAN_IAA_REPORT.md](../V5_HUMAN_IAA_REPORT.md)); never promoted. |
| `data/annotations/human_labeled_batches_v6_9/` | **V6.9 Incremental Human Batches** | **`508` labeled (`291` threads)** + `36` adjudication + `105` quarantined | **Research Expansion (`batch_001`–`007`, not yet deployed):** `7` pseudonymized reviewers; `25` rows (`batch_005`) flagged as illustrative templates; no double annotation; zero raw Reddit IDs (`id_registry.json`), zero overlap with frozen `Test-V1` (`0/37`) or `test_pool` (`0/261`). Combined `trainval` = `875` (`399` threads). |
| `data/annotations/multilingual_eval_real_v1.csv` | Phase 2 real LID & span eval | `84` real comments | Human-reviewed real benchmark (`88.10%` acc, `95.83%` selective acc, `100%` script acc). |
| `data/annotations/multilingual_eval_synthetic_probes_v1.csv` | Phase 2 synthetic capability probe | `24` synthetic probes | **Strictly isolated diagnostic** covering Devanagari, Bengali, Odia, Banglish, Roman-Odia. |
| `data/annotations/issue_solution_eval_v1.csv` | Issue–solution mapping dev eval | `64` real candidate pairs (`8`/issue) | Human-graded `0/1/2` dev-set (`86.57%` F1 vs. TF-IDF `80.00%`). |
| `data/annotations/resolution_eval_v1.csv` | Resolution state & contradiction dev eval | `40` real threads | Dev-set stratified across all 4 states + contradictions (`80.0%` V6.2 / `82.5%` V6.3; `0/33` false resolution claims). |
| `data/annotations/bertopic_human_review_v1.csv` | BERTopic v1 cluster review & labeling | `35` clusters (`105` centroid rows) | Manually reviewed & refined all 35 labels (`4.51/5.0` mean coherence, 1 reviewer). |
| **6 Blind Evaluation Packages (`707` items total)** | `v6_3_package/` + `v6_5_package/` + `v6_9_test_v2_package/` | **`707` unannotated blind items** | **Pending independent dual-human annotation:** IAA Round-2 (`80`), V6.5 `6:1` Train (`185`), **V6.9 `Test-V2` Held-Out (`25`, `1`/thread strictly from untouched `test_pool`)**, Linking v2 (`180`), Resolution v2 (`120`), Multilingual Bn/Or v2 (`117`). |

### 6.3 Illustrative Anonymized Cleaned Samples
- **English Advice (`cmt_00016`, `post_0004`, `financial_concerns`):** *"If you are withdrawing 15 days before classes start, they have to do a full refund except for charges to the tune of 1k..."*
- **Hinglish Contradictory Pending (`cmt_03132`, `post_0319`, `administrative_communication`):** *"Ye log phone bhi nhi utha te hai 🫩"* (`hi-en`, Latin, normalized variant `nhi → nahi`, emoji `🫩` preserved).
- **Mixed Devanagari-Latin (`cmt_01610`, `post_0158`):** *"Hn,hn chor unko, congrats ,tum party do bhai, गोलगप्पे khilao ab to ;)"* (`hi-en`, `mixed` script).
- **Romanized Odia-English (`cmt_01936`, `post_0183`):** *"Bhai nit ra try kar \n Ae sabu kana pasuchu"* (`or-en`, Latin, multi-span).
