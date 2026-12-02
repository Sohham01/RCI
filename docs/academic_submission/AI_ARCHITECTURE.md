# Deliverable 4 — Reddit Community Intelligence (RCI V6.9) AI Architecture Document

> **Document ID:** `RCI-V6.9-D4` · **Navigation:** [← Deliverable 3 (Prototype)](./DELIVERABLE_3_PROTOTYPE_GUIDE.md) · [Submission Index](./README.md) · [Deliverable 5a (Math) →](./MATHEMATICAL_FOUNDATIONS.md)  
> **Project Title:** AI-Powered Discovery of Student Issues and Solutions from Multilingual Reddit Discussions  
> **System Scope:** Production Studio `v6.1.0` (Sections 1–16) + Non-Deployed Experimental Research Track `V6.3–V6.9` (Section 17). Editable visual diagram: [`docs/diagrams/rci-architecture.svg`](../diagrams/rci-architecture.svg).

---

## 1. Problem Definition

Indian Institute of Management (IIM) applicants, current students, and alumni debate admissions, waitlists, placements, tuition ROI, loans, curriculum, hostels, and campus life on public Reddit communities using English, Romanized Hindi (`hi-en` / `hi`), Devanagari, Romanized Bengali/Odia (`bn-en` / `or-en`), Gen-Z slang, and expressive emojis. RCI solves the central research question:

> *"Can an AI system automatically discover the major issues discussed by the IIM community on Reddit and determine whether, and how, the Reddit community provides solutions to those issues?"*

Rather than a sentiment dashboard, RCI implements a traceable **5-stage analytical chain**:
$$\text{ISSUE} \rightarrow \text{DISCUSSION} \rightarrow \text{COMMUNITY RESPONSE} \rightarrow \text{SOLUTION} \rightarrow \text{RESOLUTION EVIDENCE}$$

---

## 2. Data Acquisition

- **Production Studio Snapshot (`v6.1.0`):** Read-only anonymized snapshot of public IIM/MBA Reddit threads across 8 subreddits (`r/IIMSambalpurUG`, `r/MBAIndia`, `r/IIMCATPreparation`, `r/CATPrep`, `r/iim_CAT`, `r/CATStudyRoom`, `r/CATpreparation`, `r/Indian_Academia`) collected via public Arctic Shift archive snapshots (`365` threads, `3,557` comments). Zero live Reddit or Arctic Shift collection occurs at runtime.
- **Expanded Research Corpus (`V6.3–V6.5`, Experiments Only):** Additive zero-PII cohorts (`data/corpus_v6_3/`, `data/corpus_v6_4/`, `data/corpus_v6_5/`) scale unannotated coverage to **`1,824` threads / `25,160` comments across `17` communities** under a thread-grouped `6:1` split (`1,563` `train_pool` / `261` `test_pool`, `0` overlap).
- **Privacy & Anonymization:** All Reddit usernames, raw base36 IDs, emails, phone numbers, and Reddit URLs are removed; IDs are pseudonymized (`post_0001..0365`, `cmt_00001..03557`, `post_v6X_XXXX`, `post_hb_XXXX`). Parent-comment hierarchy (`parent_reddit_id`) and UTC timestamps (`created_at`) are preserved intact.
- **Four-Field Provenance Separation:** `collection_authorization`, `research_use_authorization`, `model_training_authorization`, and `public_redistribution_permission` are stored and served as separate metadata fields (never inferred from ingestion).

---

## 3. Data Preprocessing

- **Noise Hygiene:** AutoModerator boilerplate, bot comments, GIF-only embeds, and `[deleted]` stubs are filtered prior to unsupervised topic modeling (`3,557 → 3,459` eligible documents in Studio), while `original_text` is never destroyed on any record.
- **Non-Destructive Informal Normalization (`context_normalizer.py` & `indian_reddit_lid.py`):**
  - **Context-Aware Gen-Z Slang Disambiguation:** Distinguishes evaluative Gen-Z `mid` (*"mess food is mid"* → `mediocre`) from literal compounds (*"mid sem"*, *"mid Dec"*), `based` vs. *"based on"*, and `cooked` (*"we are cooked"* → `overwhelmed doomed`) vs. *"freshly cooked food"*. Preserves tone terms (`bhai`, `bro`, `yaar`, `lol`, `lmao`) in metadata. Touches `23.9%` (`849 / 3,557`) of Studio comments.
  - **Affect-Preserving Emoji Semantics (`emoji_normalizer.py`):** Emojis are never deleted by default; curated affect mappings translate `😭`, `💀`, `🤡`, `🔥`, `🙏`, `👍`, `🤣`, etc. into semantic affect phrases while keeping `original_text` intact.
  - **Romanized Indic Variant Unification (`normalize_romanized_indic`):** Maps spelling variants (`nhi/nahin → nahi`, `bohot/boht → bahut`, `krna → karna`, `valo → bhalo`, `kemti → kemiti`) with exact span-level `transformations` metadata.

---

## 4. Language Handling

Implemented in pure Python stdlib (`backend/app/services/nlp/indian_reddit_lid.py`):
- **Language vs. Script Separation:** Explicitly decouples Unicode script (`latin`, `devanagari`, `bengali`, `odia`, `mixed`, `unknown`) from language (`en`, `hi`, `bn`, `or`, `hi-en`, `bn-en`, `or-en`, `und`). Romanized Hindi in Latin script is never auto-labelled English; proper-noun guards prevent institution names like *"Bodh Gaya"* from triggering Hindi verb *"gaya"*.
- **Span-Level Identification (`detect_language_spans`):** Splits comments along sentence/line/danda boundaries with character offsets `[start, end)`, preventing multi-language comments (`78` across Studio) from being forced into one monolingual label.
- **Explicit Uncertainty & Abstention:** Computes calibrated heuristic confidence and abstains (`abstain = True`, `uncertainty_flag = "low_evidence_abstain"`) on numeric scores, emoji-only replies, and ultra-short ambiguous utterances (`88.10%` accuracy vs. `78.6%` baseline, `95.83%` selective accuracy, `100.0%` script accuracy on `n = 84` manually reviewed real comments).

---

## 5. Topic Discovery (Dual-Method Coexistence: NMF v1 + BERTopic v1)

- **Preserved NMF v1 Baseline (`nmf_topic_discoverer.py` → `topic_discovery.json`):** TF-IDF (word 1–2 grams, `8,000` vocab) + `NMF(n_components=10, init="nndsvda", random_state=42)`. Provides 100% document assignment (`0` outliers) and deterministic stability. Kept untouched as default.
- **Companion BERTopic v1 Pipeline (`ml/topics/bertopic/` → `bertopic_v1_topics.json` + SafeTensors):**
  1. Multilingual dense embeddings via **`intfloat/multilingual-e5-small`** (MIT, `384-dim`, `2.37 ms/doc` GPU; selected over `paraphrase-multilingual-MiniLM-L12-v2` and mean-pooled `muril_dapt_wwm`, which collapsed due to MLM anisotropy).
  2. Deterministic UMAP (`n_neighbors=15, n_components=5, metric="cosine", random_state=42`).
  3. Density-based HDBSCAN (`min_cluster_size=25, min_samples=8, cluster_selection_method="eom"`), discovering **35 natural semantic clusters** without forcing `K=10` and explicitly preserving **1,320 outliers (`38.2%`) in topic `-1`**.
  4. Indic-script-safe `CountVectorizer(token_pattern=r"(?u)[A-Za-z0-9\u0900-\u0d7f]{2,}", min_df=1)` + BM25 `ClassTfidfTransformer(bm25_weighting=True, reduce_frequent_words=True)`.
  5. Tracked in [`ml/artifacts/topic_models/registry.json`](../../ml/artifacts/topic_models/registry.json) (`4.51 / 5.0` human coherence, 1 reviewer; 7-seed stability check shows `[35, 31, 2, 30, 33, 34, 32]` topics with `mean ARI = 0.43`, confirming why BERTopic is exploratory alongside NMF).

---

## 6. Issue Classification

- **Task:** 8-label multi-label classification (`academic_workload`, `administrative_communication`, `campus_infrastructure`, `curriculum_teaching`, `extracurriculars`, `financial_concerns`, `hostel_facilities`, `placements`).
- **Architecture:** Strictly inductive 5-fold ensemble of **`muril_dapt_strict_inductive_wwm_8ep`** (`##`-aligned Whole-Word Masking DAPT with `0/44` test-thread overlap) using native `[CLS] reply [SEP] parent_or_title [SEP]` segment pairs (`max_length=256, truncation="only_second"`), **Asymmetric Loss (ASL, $\gamma_-=2, m=0.05$)**, bounded OOF thresholds (`[0.30, 0.70]`), and per-label monotonic OOF Platt calibration (`ECE = 0.012`).
- **Verified Performance (`v6.1.0` on `n = 92` frozen test):** **`60.83%`** Macro F1 (`OOF 58.61%`; `3-seed mean 59.85% ± 0.99%`; `+15.11 pp` vs. V5 `45.72%`, `p = 0.992`).

---

## 7. Sentiment and Emotion

- **Sentiment (3-class single-label: `negative`, `neutral`, `positive`):** `muril_dapt_strict_inductive_wwm_8ep`, `comment_only` input (preventing OP title affect bleed), class-weighted cross-entropy (`CE-W`), 5-fold logit ensemble (`T = 1.0`). Frozen test: **`65.11%`** Macro F1 (`OOF 69.22%`, `ECE = 0.104`).
- **Emotion (6-label multi-label: `confidence`, `curiosity`, `frustration`, `gratitude`, `hope`, `stress`):** `muril_dapt_strict_inductive_wwm_8ep`, `comment_only`, ASL + bounded OOF thresholds + OOF Platt calibration (`ECE = 0.007`). Frozen test: **`61.04%`** Macro F1 (`OOF 61.58%`).

---

## 8. Community Response Classification

- **Locked Canonical 6-Class Taxonomy:** `1. agreement`, `2. personal_experience`, `3. opinion`, `4. advice`, `5. solution`, `6. counterargument`.
- **Architecture:** 5-fold group-aware ensemble (`comment_only` input preventing reply-role bleed). Deployed `v6.1.0` uses zero-DAPT **`xlm-roberta-base`** (`CE-W`, `T = 1.0`), achieving **`56.42%`** frozen test Macro F1 (`OOF 49.66%`, `ECE = 0.066`) vs. `MuRIL-DAPT` alone at `53.52%`.

---

## 9. Solution Detection

- **Task:** Binary classification (`not_solution` vs. `solution`) identifying concrete actionable remedies separately from general opinions or vague advice.
- **Architecture:** Zero-DAPT **`xlm-roberta-base`** 5-fold ensemble, `comment_only`, `CE-W`, `T = 1.0`.
- **Verified Performance (`v6.1.0` on `n = 92` frozen test):** **`84.57%`** Macro F1 (`OOF 76.17%`, `ECE = 0.104`) vs. `MuRIL-DAPT` alone at `74.44%` and LogReg TF-IDF at `64.16%`.

---

## 10. Issue–Solution Mapping

Implemented in [`ml/linking/contextual_mapper.py`](../../ml/linking/contextual_mapper.py) alongside preserved `TfidfCosineIssueSolutionLinker`:
- Fuses 4 positive signals (`0.38 × E5 multilingual cosine + 0.14 × TF-IDF cosine + 0.18 × thread/parent structural context + 0.30 × upstream detector confidence`) minus an explicit **negation/contradiction/non-actionable penalty** (`p_neg ∈ [0, 0.55]`) rejecting `[Removed]`, bare URLs, DM redirects, sarcasm, and dismissals.
- Links `951` of `1,392` evaluated candidates (`verification_status: "model_inferred"`) into `282` semantic solution clusters across `196` threads and all 8 domains via cosine `AgglomerativeClustering`.
- Dev-set evaluation (`n = 64` manually reviewed real pairs): Pairwise F1 **`86.57%`** vs. TF-IDF `80.00%` (`+6.57 pp`), FPR **`13.33%`** vs. `16.67%`, **`P@3 = 100.0%`**, `MRR = 1.00`. Independent `180`-pair blind v2 test is staged and pending annotation.

---

## 11. Unresolved Issue Detection

Implemented in [`ml/linking/resolution_engine.py`](../../ml/linking/resolution_engine.py) alongside `EvidenceBasedResolver`:
- Formalizes all 4 distinct states (`reported_success`, `reported_pending`, `proposed_only`, `insufficient_evidence`) and 4 verdict tiers (`Resolved`, `Partially Resolved`, `Unresolved`, `Insufficient Evidence`).
- Evaluates 8 explainable signals including **explicit procedural-failure vs. rhetorical contradiction detection** (`26` contradictory threads in Studio), elapsed discussion span, Phase 4 solution relevance, and confidence volume guard.
- Enforces two hard guardrails: (1) `proposed_only` score is capped at `0.58` so proposals never claim `Resolved` without outcome confirmation; (2) discussion volume never boosts `resolution_score`.
- Dev-set evaluation (`n = 40` real threads): served V6.2 achieves **`80.0%`** 4-state accuracy (`82.52%` Macro F1, **`0.00%` (`0/33`) false resolution claims**, `98.51%` unresolved F1); the experimental V6.3 timestamp-corrected re-run reaches `82.5%` accuracy (`12 / 55 / 147 / 151` across `365` threads vs. served `12 / 34 / 162 / 157`). Independent `120`-thread blind v2 test is pending.

---

## 12. Hardware Architecture

- **Offline ML Training & Embedding Node:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` VRAM, CUDA `13.2`, PyTorch `2.14.1+cu132`, `bfloat16` AMP), Python `3.14.6`.
- **Measured Throughput:** Single-task MuRIL/XLM-R `1.82–5.47 ms/cmt` GPU (`48.9 ms/cmt` CPU); `multilingual-e5-small` `2.37 ms/doc` GPU (`8.21s` for `3,459` docs); TF-IDF + LogReg `0.69 ms/cmt` CPU.
- **Memory Discipline:** Multi-checkpoint sweeps execute via isolated subprocesses with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and gradient checkpointing for large-vocab `XLM-R` WWM DAPT.

---

## 13. Software Architecture

```mermaid
flowchart LR
    A["Anonymized Reddit Archive\n(365 Studio / 1,824 Research)"] --> B["Offline ML & NLP Pipelines\n(RTX 4060 GPU / Python 3.14)"]
    B --> B1["NMF v1 + BERTopic v1\n(SafeTensors + Registry)"]
    B --> B2["5-Task Strictly Inductive Models\n(MuRIL-DAPT-WWM + XLM-R)"]
    B --> B3["Phase 4 E5 Mapper + Phase 5\nExplainable Resolution Engine"]
    B1 & B2 & B3 --> C["Compact Read-Only Serving JSONs\n(ml/artifacts/live_corpus/)"]
    C --> D["FastAPI Pure-Stdlib Backend\n(/api/demo/* · Zero ML Deps)"]
    D --> E["Native ES Module Studio SPA\n(10 Interactive Views · Zero Build)"]
```

---

## 14. Training and Evaluation (Reconciled with `evaluation.json`)

- **Strict Inductive Split Isolation:** All `44` frozen-test & same-title threads (`749` comments) excluded from WWM DAPT (`0/44` overlap, held-out perplexity `88.32 → 25.23`); `trainval_v1 (n = 367)` partitioned via 5-fold `post_id`-grouped CV.
- **Strict OOF Governance Audit:** Primary unbiased headline is **`64.62%`** strict 3-seed Macro F1 (`65.01%` V6.0 pure neural). Deployed `v6.1.0` (`65.59%*`, `OOF 63.05%`) is explicitly marked **`POST-HOC`** because two variants were reverted after test scores were observed.
- **4-Architecture Frozen-Test Comparison (`n = 92`, `37` unseen threads, exact `evaluation.json` figures):**

| Architecture (5-Fold Group CV) | Issue | Solution | Sentiment | Response | Emotion | **5-Task Mean** | Mean ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CNN (1D TextCNN)** | `27.70%` | `60.65%` | `56.62%` | `37.72%` | `27.77%` | `42.09%` | `0.094` |
| **ANN (2-Layer MLP)** | `35.79%` | `55.28%` | `49.09%` | `35.64%` | `42.29%` | `43.62%` | `0.093` |
| **Logistic Regression (TF-IDF)** | `39.80%` | `64.16%` | `60.88%` | `38.17%` | `46.55%` | `49.91%` | `0.098` |
| **MuRIL-DAPT-WWM Alone** | `60.83%` | `74.44%` | `65.11%` | `53.52%` | `61.04%` | `62.99%` | **`0.053`** |
| **Deployed V6.1 (`MuRIL-WWM + XLM-R`)** | **`60.83%`** | **`84.57%`** | **`65.11%`** | **`56.42%`** | **`61.04%`** | **`65.59%*`** *(strict 3-seed: **`64.62%`**)* | `0.059` |

---

## 15. Deployment

- **Dual Target Design:**
  1. **Local Docker (`docker-compose.yml`):** Non-root FastAPI web container + loopback-only PostgreSQL 16 (`127.0.0.1:5432`) serving both static SPA and `/api/demo/*` at `http://localhost:8000/app`.
  2. **Vercel Serverless (`vercel.json`, `api/index.py`):** Installs ONLY `fastapi` + `pydantic` (`requirements.txt`), bundling `ml/artifacts/live_corpus/*.json` directly. Verified via zero-ML import audit (`16/16` endpoints HTTP `200`, strict CSP & security headers).

---

## 16. Limitations

1. **Annotation Governance:** V1 labels (`459`) come from one curator against a written rubric; the V2 blind IAA check passed `0/5` gates ($\kappa \in [0.26, 0.46]$), and newer V6.9 batches (`508`) are not double-annotated.
2. **Compact Frozen Test Set (`n = 92`, `37` threads):** Rare classes (`hostel_facilities`, `extracurriculars`, `agreement`) have narrow support and noisy per-class intervals; blind `Test-V2` (`25` items from `test_pool`) is prepared to expand held-out evaluation without altering `Test-V1`.
3. **Language Skew:** Only `133` Bengali and `18` Odia comments exist across all `25,160` research comments (`0` native-script Bengali/Odia in the `84`-item real audit), so native-script recall remains unmeasurable on real data.
4. **UMAP/HDBSCAN Seed Sensitivity:** BERTopic leaves `38.2%` unassigned and collapsed to `2` topics on `1` of `7` seeds (`mean ARI = 0.43`), keeping NMF as default.
5. **Observation-Window Censoring & Representativeness:** Resolution relies on in-thread self-reports (`proposed_only` cannot observe offline outcomes), and Studio is `57.8%` `r/IIMSambalpurUG` (`11.6%` in research corpus). Findings are observational, not causal.

---

## 17. Experimental Research Track (`V6.3–V6.9` · Strictly Non-Deployed)

All architectures below were benchmarked offline without modifying the deployed `v6.1.0` Studio artifacts:

| Experiment | Module / Artifact | Protocol | Result (Macro F1) | Promotion Decision |
|---|---|---|---|---|
| **V6.3 XGBoost** | `ml/models/xgboost_baseline.py` | 5-fold group CV (`n = 367`, frozen test never touched) | `48.57%` OOF *(vs. LogReg `49.20%`)* | Not deployed (no gain over simplest baseline) |
| **V6.4 PyTorch BiGRU & Keras 3 MT** | `ml/models/pytorch_bigru.py`, `keras_multitask.py` | 7-fold group CV (`n = 367`, OOF-only) | `50.61%` BiGRU OOF | Not deployed (below dense embeddings & transformers) |
| **V6.6 `10×` WWM DAPT + Stacking** | `run_v66_dapt_10x.py`, `v66_architecture.py` | 4-ep LLRD WWM on `18,822` leak-free `train_pool` docs; 7-fold OOF / frozen test | `67.31%` OOF / `64.44%` test (`ppl 23.89 / 23.12`) | Not deployed (OOF gain shrank on frozen test) |
| **V6.7 Hybrid Embeddings & Tri-MLP** | `ml/models/embedding_classifiers.py` | 3-seed × 7-fold OOF / frozen test (`E5 + MuRIL-10x + XLM-R-10x`) | Hybrid LogReg `61.45%` OOF / `59.56%` test; Tri-MLP `64.49%` OOF / `59.36%` test | Not deployed (`+11`–`+15 pp` vs. TF-IDF; feeds V6.8 blend) |
| **V6.8 Multi-Seed Ensemble** | `run_v68_multiseed_ensemble.py` | Multi-seed 7-fold (`56m` dual-neural + `21m` tri-emb = `77m`/task) | Strict per-task OOF-locked `64.12%` test; Uniform 77-model blend **`68.54%` OOF / `65.47%` test** | Not deployed (awaits dual-human IAA & expanded Test-V2 check) |
| **V6.9 Incremental Intake & `Test-V2`** | `ingest_human_annotation_batches.py`, `build_test_v2_blind_package.py` | Pure-stdlib `.xlsx`/`.csv` SHA-256 zero-PII intake + blind `test_pool` sampling | `508` train-eligible labeled (`291` threads, `105` split-quarantined) + `25`-item blind `Test-V2` | Tracked in `data/annotations/`; production remains pinned to V1 |
