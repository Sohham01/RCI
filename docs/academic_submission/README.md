# Reddit Community Intelligence (RCI) — Academic Submission Package (V6.9)

> **Project Title:** AI-Powered Discovery of Student Issues and Solutions from Multilingual Reddit Discussions  
> **Central Research Question:** *"Can an AI system automatically discover the major issues discussed by the IIM community on Reddit and determine whether, and how, the Reddit community provides solutions to those issues?"*  
> **Platform:** Reddit Community Intelligence (RCI) Studio · **Production Studio:** `v6.1.0` · **Research & Data Track:** `V6.3–V6.9` · **Repository:** [github.com/Sohham01/RCI](https://github.com/Sohham01/RCI) · **Live Studio:** [rci-ten.vercel.app/app](https://rci-ten.vercel.app/app/)

---

## Executive Snapshot

| Evaluation Dimension | Verified Benchmark | Governance & Evidence Scope |
| :--- | :--- | :--- |
| **Production Studio Corpus (`v6.1.0`)** | **365 threads · 3,557 comments** (`8` subreddits) | Pseudonymized IDs (`post_XXXX`, `cmt_XXXXX`); zero usernames, zero raw PII, 4-field separated provenance; serves live app |
| **Research Corpus (`V6.3–V6.5`)** | **1,824 threads · 25,160 comments** (`17` subreddits) | Mostly unannotated; thread-grouped `6:1` split (`1,563` `train_pool` / `261` `test_pool`, `0` overlap); rebalances `r/IIMSambalpurUG` (`57.8% → 11.6%`) |
| **5-Task Supervised Models (`v6.1.0` Deployed)** | **`64.62%` strict 3-seed Macro F1** *(headline)* | Frozen real test `n = 92` (`37` unseen threads, `0/44` DAPT overlap); post-hoc `65.59%*` (`84.57%` Solution) flagged as test-inspected diagnostic |
| **Experimental Research Track (`V6.3–V6.8`)** | **`68.54%` OOF / `65.47%` Test** (`tri_neural_emb_77m`) | Strictly non-deployed research comparators: XGBoost (`48.57%` OOF), `10×` WWM DAPT + stacking (`67.31%` OOF / `64.44%` test), V6.7 embeddings/hybrid (`59.56%` test), V6.8 multi-seed |
| **Human Annotation Expansion (`V6.9`)** | **`508` labeled (`291` threads) + `707` blind items** | `508` V6.9 batch rows (`7` reviewers, `25` flagged illustrative templates, `36` adjudication, `105` split-quarantined, `0` frozen-test overlap; not yet promoted to production) + `707` blind items across 6 packages (incl. `Test-V2` `25`) |
| **Dual Topic Discovery (NMF + BERTopic)** | **`10` NMF factors + `35` BERTopic clusters** (`3,459` docs) | NMF v1 preserved as default; BERTopic v1 (`multilingual-e5-small`) **35/35 human-reviewed (`4.51 / 5.0` coherence)**, `1,320` explicit `-1` outliers (`38.2%`), 7-seed `mean ARI = 0.43` |
| **Multilingual Span LID & Romanization** | **`88.10%` acc · `95.83%` selective · `100%` script** | Human-reviewed real benchmark (`n = 84`); `95.52%` code-mix F1, `90.91%` multi-span F1; synthetic probes (`n = 24`) isolated |
| **Contextual Issue–Solution Mapping** | **`86.57%` Pairwise F1 · `100%` P@3 · `13.33%` FPR** | Dev-set (`n = 64` pairs, `+6.57 pp` vs. TF-IDF `80.00%`); **`951` links across `282` clusters / `196` threads** (`180`-pair blind v2 test pending) |
| **Explainable Unresolved-Issue Engine** | **`0.00%` false resolution claims (`0/33`) · `98.51%` Unres. F1** | Dev-set (`n = 40` threads: `80.0%` served V6.2 / `82.5%` V6.3 re-run); Studio serves `12 / 34 / 162 / 157` (`26` contradictory threads; `120`-thread blind v2 test pending) |
| **Production Engineering & QA** | **`2,247+` offline tests · `51/51` ML suite · `16/16` Vercel checks** | Dual Dusk Dark & Daylight Bone Light SaaS Studio, `11.8×` GZip+compact payload reduction (`90.6 KB`), CSV/Markdown export, zero-PII/raw-ID CI |

---

## End-to-End Research Workflow

```mermaid
flowchart LR
    A["Anonymized Reddit<br/>365 Studio · 1,824 Research Threads"] --> B["Span LID & Script ID<br/>88.1% Acc · 100% Script"]
    B --> C["Context Slang & Emoji<br/>Non-Destructive Layer"]
    C --> D["Dual Topic Discovery<br/>NMF v1 (10) + BERTopic v1 (35)"]
    C --> E["5-Task Strict OOF Ensembles<br/>MuRIL-DAPT-WWM + XLM-R"]
    E --> F["Contextual E5 Mapper<br/>951 Links · 282 Clusters"]
    F --> G["8-Signal Resolution Engine<br/>0% False Claims · 26 Contradictions"]
    D --> H["Evidence-Linked Studio<br/>Dual Theme · CSV/MD Export"]
    G --> H
```

---

## Consolidated Deliverables Index (Deliverables 1–6 + Presentation & Ledger)

| # | Deliverable | Document | Status | Scope & Key Contents |
| :---: | :--- | :--- | :---: | :--- |
| **D1** | **Real-Life Scenario Video Package** | [`DELIVERABLE_1_VIDEO_PACKAGE.md`](./DELIVERABLE_1_VIDEO_PACKAGE.md) | Video Ready *(recorded externally)* + Script/Storyboard | Complete 3m 15s voiceover script, 6-scene storyboard, and live Studio shot list accompanying the recorded video submission. |
| **D2** | **Reddit Dataset & Provenance Package** | [`DELIVERABLE_2_DATASET_PACKAGE.md`](./DELIVERABLE_2_DATASET_PACKAGE.md) | Up to Date (`V6.9`) | Studio (`v6.1.0`) + Research (`V6.3–V6.5`) schemas, data dictionary, 4-field provenance authorizations, exact language distributions, V6.9 human batches (`508`), and all `707` blind evaluation items. |
| **D3** | **AI / NLP Prototype Guide** | [`DELIVERABLE_3_PROTOTYPE_GUIDE.md`](./DELIVERABLE_3_PROTOTYPE_GUIDE.md) | Up to Date (`V6.9`) | Docker, local Python & slim Vercel deployment guides, 13-endpoint API reference, human-reviewed BERTopic I/O samples, 10 Studio views + walkthrough screenshots, and verified QA commands. |
| **D4** | **AI System Architecture** | [`AI_ARCHITECTURE.md`](./AI_ARCHITECTURE.md) | Up to Date (`V6.9`) | End-to-end architecture across all 16 production layers + Section 17 documenting the non-deployed `V6.3–V6.9` research track, reconciled with `evaluation.json`. |
| **D5a** | **Mathematical Foundations** | [`MATHEMATICAL_FOUNDATIONS.md`](./MATHEMATICAL_FOUNDATIONS.md) | Up to Date (`V6.9`) | Exact mathematical formulations mapped directly to repository modules (production `v6.1.0` + `V6.6–V6.8` universal WWM, gated reply context, nested simplex stacking & hybrid fusion). |
| **D5b** | **System Pseudocode** | [`SYSTEM_PSEUDOCODE.md`](./SYSTEM_PSEUDOCODE.md) | Up to Date (`V6.9`) | Reproducible end-to-end pipeline pseudocode matching exact implemented classes, thresholds, artifact schemas, and V6.9 zero-PII batch intake. |
| **D6** | **Final Community Insight Report** | [`FINAL_INSIGHT_REPORT.md`](./FINAL_INSIGHT_REPORT.md) | Up to Date (`V6.9`) | Evidence-backed answers to all 9 research questions (`Q1–Q9`) with reconciled metrics, V6.3 stability/resolution re-runs, V6.5 rebalancing, and strict scope separation. |
| **Slides** | **Final Presentation Deck (Dec 2026)** | [`RCI_Final_Presentation_Dec2026.pdf`](./RCI_Final_Presentation_Dec2026.pdf) | Complete (20 slides) | Final DSAI-306 Team 2 deck with scope badges on every metric *(companion speaker guide: [`RCI_V6_Team_Presentation_Guide.pdf`](./RCI_V6_Team_Presentation_Guide.pdf))*. |
| **Ledger** | **Master Evidence Ledger** | [`../submission/EVIDENCE_LEDGER.md`](../submission/EVIDENCE_LEDGER.md) | Complete | Slide-by-slide and deliverable-by-deliverable traceability ledger mapping every claimed figure directly to tracked repository JSON/CSV artifacts. |

> **Executable Walkthrough Notebook (with saved outputs):** [`notebooks/RCI_V6_Prototype_Walkthrough.ipynb`](../../notebooks/RCI_V6_Prototype_Walkthrough.ipynb)

---

## Supporting Technical & Experimental Reports

| Track | Report | Key Focus |
| :--- | :--- | :--- |
| **Audit & Governance** | [`V6_PRE_IMPLEMENTATION_AUDIT.md`](../V6_PRE_IMPLEMENTATION_AUDIT.md) | Requirement-by-requirement audit against the original academic problem statement |
| **Topic Discovery** | [`BERTOPIC_IMPLEMENTATION_AND_COMPARISON.md`](../BERTOPIC_IMPLEMENTATION_AND_COMPARISON.md) · [`V6_3_BERTOPIC_STABILITY_REPORT.md`](../V6_3_BERTOPIC_STABILITY_REPORT.md) | Fair `3,459`-doc comparison of NMF v1 vs. BERTopic v1 (`4.51/5.0` coherence) + 7-seed stability (`mean ARI 0.43`) |
| **Multilingual NLP** | [`MULTILINGUAL_PROCESSING_EVALUATION.md`](../MULTILINGUAL_PROCESSING_EVALUATION.md) | Span-level LID, script separation, Romanized normalization & abstention benchmarks (`n = 84` real / `n = 24` synthetic) |
| **Informal Text Ablation** | [`SLANG_EMOJI_ABLATION.md`](../SLANG_EMOJI_ABLATION.md) | 5-task context-aware Gen-Z slang (`mid`/`based`/`cooked`) & affect-emoji ablation (`20` TF-IDF + `100` GPU folds) |
| **Issue–Solution & Resolution** | [`ISSUE_SOLUTION_MAPPING_REPORT.md`](../ISSUE_SOLUTION_MAPPING_REPORT.md) · [`UNRESOLVED_ISSUE_METHODOLOGY.md`](../UNRESOLVED_ISSUE_METHODOLOGY.md) · [`V6_3_LINKING_AND_RESOLUTION_EVAL_REPORT.md`](../V6_3_LINKING_AND_RESOLUTION_EVAL_REPORT.md) | Multilingual E5 contextual mapper (`86.57%` F1), 8-signal resolution engine (`0.00%` false claims), and V6.3 corrected timestamp re-run (`12/55/147/151`) |
| **Model Optimization (`V5–V6.8`)** | [`V5_MODEL_IMPROVEMENT_REPORT.md`](../V5_MODEL_IMPROVEMENT_REPORT.md) · [`V6_3_XGBOOST_BENCHMARK_REPORT.md`](../V6_3_XGBOOST_BENCHMARK_REPORT.md) · [`V6_4_PYTORCH_KERAS_BENCHMARK_REPORT.md`](../V6_4_PYTORCH_KERAS_BENCHMARK_REPORT.md) · [`V6_6_DAPT10X_GATED_CONTEXT_STACKING_REPORT.md`](../V6_6_DAPT10X_GATED_CONTEXT_STACKING_REPORT.md) · [`V6_7_TFIDF_VS_EMBEDDING_BENCHMARK_REPORT.md`](../V6_7_TFIDF_VS_EMBEDDING_BENCHMARK_REPORT.md) · [`V6_8_MULTISEED_ENSEMBLE_PROMOTION_REPORT.md`](../V6_8_MULTISEED_ENSEMBLE_PROMOTION_REPORT.md) | Strict inductive DAPT (`88.32 → 25.23` PPL), 4-architecture benchmarks, XGBoost, BiGRU/Keras, `10×` WWM DAPT, TF-IDF vs. Tri-Embeddings, and V6.8 multi-seed ensemble (`68.54%` OOF / `65.47%` test) |
| **Corpus & Annotation Expansion** | [`V6_3_DATASET_EXPANSION_REPORT.md`](../V6_3_DATASET_EXPANSION_REPORT.md) · [`V6_4_IIM_CORPUS_EXPANSION_REPORT.md`](../V6_4_IIM_CORPUS_EXPANSION_REPORT.md) · [`V6_5_6_1_CORPUS_AND_BENCHMARK_REPORT.md`](../V6_5_6_1_CORPUS_AND_BENCHMARK_REPORT.md) · [`human_labeled_batches_v6_9/README.md`](../../data/annotations/human_labeled_batches_v6_9/README.md) · [`v6_9_test_v2_package/README.md`](../../data/annotations/v6_9_test_v2_package/README.md) | Leak-free `1,824`-thread / `25,160`-comment `6:1` split, V6.9 zero-PII batch intake (`508` rows), and blind `Test-V2` (`25` items) |
| **Cross-Model & QA** | [`CROSS_MODEL_INSIGHT_ENGINE.md`](../CROSS_MODEL_INSIGHT_ENGINE.md) · [`V6_QA_AND_READINESS_REPORT.md`](../V6_QA_AND_READINESS_REPORT.md) · [`ARTICLE_ZERO_LEAKAGE_EVALUATION.md`](../ARTICLE_ZERO_LEAKAGE_EVALUATION.md) | Evidence-linked observation/interpretation separation, QA log, and zero-leakage methodology write-up |

---

## Quick Verification Commands

```bash
# 1. Start the full local SaaS Studio via Docker Compose (http://localhost:8000/app)
docker compose up -d --build web

# 2. Run the complete offline backend test suite
PYTHONPATH=.:backend pytest backend/ --ignore=backend/test_migrations_postgres.py -q
```
