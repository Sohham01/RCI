# Catching Data Leakage in Multilingual Reddit NLP: Zero Test-Thread DAPT Overlap, OOF Governance, and 64.62% 5-Task Macro F1

*By Sohham Choudhary — B.S. Data Science & AI, IIM Sambalpur · [Live RCI Studio](https://rci-ten.vercel.app/app/) · [Source Repository](https://github.com/Sohham01/RCI)*

---

When I started building **Reddit Community Intelligence (RCI)** — a multilingual NLP research platform analyzing public Indian MBA and CAT discussions across eight subreddits (`r/IIMSambalpurUG`, `r/MBAIndia`, `r/CATpreparation`, and related communities) — the hardest problem wasn't picking a bigger Transformer. It was catching all the subtle ways evaluation metrics lie to you on threaded social media text.

By `v6.1.0`, enforcing strict inductive isolation, honest out-of-fold (OOF) model selection, and calibration lifted 5-task Macro F1 on untouched real Reddit threads from **59.48% (historical transductive V5)** to **64.62% strict 3-seed OOF mean (`65.01%` V6.0 pure neural)** — while keeping **0 out of 44** test threads in domain-adaptive pretraining and cutting calibration error by **12× to 22×**.

Here are the five engineering lessons that made the biggest difference.

---

## 1. Random Splits Leak Thread Context — Group Everything by `post_id`

Reddit comments aren't independent documents. Replies inside the same thread share vocabulary, inside jokes, program acronyms, and conversational context. A standard stratified `train_test_split` scatters comments from the same thread across both train and test, inflating F1 by letting models memorize thread-specific cues.

In RCI, every experiment splits strictly by `post_id`:

- **Labeled set (`real_reddit_labeled_v1`):** `459` curator-reviewed real Reddit comments across `200` threads (`0` synthetic rows).
- **Train/Val:** `367` comments across `163` threads evaluated with **5-fold `post_id`-grouped cross-validation**.
- **Frozen Held-Out Test:** `92` untouched real comments across `37` completely unseen threads.

---

## 2. Transductive DAPT Is Silent Leakage — Isolate Test Threads Before Pretraining

Domain-Adaptive Pretraining (DAPT) via Masked Language Modeling on unlabeled forum posts works remarkably well for Hinglish and campus slang — *until* your unlabeled corpus accidentally contains comments from your held-out test threads or cross-posted same-title threads.

To make RCI `v6.0+` **strictly inductive**, I excluded all **44 frozen-test and same-title threads (`749` comments)** before running continued Whole-Word Masking (`##`-aligned WWM) MLM on `google/muril-base-cased` for 8 epochs over `2,135` unlabeled texts:

- **Test-thread DAPT overlap:** **`0 / 44`** (verified programmatically on every CI run).
- **Held-out unseen-thread WWM validation perplexity (`347` disjoint texts):** dropped from **`88.32` (Epoch 0) → `25.23` (Epoch 8)**.

Even with zero peeking at test threads, domain adaptation gave MuRIL genuine traction on Romanized Hindi (`hi-en`, `9.6%` of the corpus) and domain abbreviations where off-the-shelf language detectors misfired (`langdetect` showed a `60.6%` Indic error rate versus `0` bogus European tags in our custom `IndianRedditLID`).

---

## 3. One Backbone Didn't Win Every Task — Let Strict OOF Pick Per Task

Instead of forcing a single model across all five supervised tasks, I benchmarked four architectures apples-to-apples on the exact same 5-fold `post_id`-grouped splits (`n = 92` frozen real test):

| Architecture (5-Fold Group CV) | Frozen Real Test F1 | Mean 5-Bin ECE | Latency / Comment |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Word+Char TF-IDF) | `49.91%` | `0.098` | `0.69 ms` |
| ANN (2-Layer GELU + LayerNorm MLP) | `43.62%` | `0.093` | `0.72 ms` |
| 1D Multi-Kernel TextCNN (`k=2..5`) | `42.09%` | `0.094` | `0.13 ms` |
| MuRIL-DAPT-WWM (Strict Inductive) | `62.99%` | `0.053` | `5.42 ms` |
| **Deployed V6.1 (`MuRIL-WWM + XLM-R`)** | **`64.62%` strict OOF** | **`0.059`** | `5.47 ms` |

Per-task OOF selection revealed a sharp split in inductive bias:

- **`MuRIL-DAPT-WWM`** won **Issue Taxonomy (`60.83%`, 8-label with `parent_pair` reply context + Asymmetric Loss)**, **Sentiment (`65.11%`)**, and **Emotion (`61.04%`, ASL)**.
- **`XLM-RoBERTa-base`** (zero DAPT!) won **Solution Detection (`84.57%`)** and **6-class Response Role (`56.42%`)**.

Pairing Asymmetric Loss with **out-of-fold monotonic Platt calibration** cut Issue ECE to **`0.012`** and Emotion ECE to **`0.007`** (a **12×–22×** reduction in overconfidence) without ever tuning on the test split.

---

## 4. Saying "No" to Your Own Expansion Data

Midway through the project, I built an expanded label set (Track B V2) and ran a 50-item blind human inter-annotator review comparing a human reviewer against the Pass-1 rubric. It failed **`0 / 5`** threshold gates.

The tempting move is to average it in anyway and celebrate a bigger dataset. Instead, I **blocked Track B V2 in code**, documented the exact failure in `V5_HUMAN_IAA_REPORT.md`, kept production pinned strictly to Track A V1, and built a local loopback-only Annotation Studio (`127.0.0.1:8765`) plus an 80-item blind two-annotator Round-2 package to establish genuine multi-human IAA before promoting new labels.

---

## 5. Offline GPU Training, Zero-ML `<10 ms` Serverless Serving

A research platform nobody can inspect isn't useful. Running PyTorch models cold on serverless functions is slow and expensive — so RCI separates offline GPU batch inference from production serving:

1. Offline batch pipelines compile calibrated 5-fold predictions, dual topic maps (preserved 10-factor NMF + 35 human-reviewed Multilingual-E5 BERTopic clusters), and E5 issue–solution links (`86.57%` F1 across `951` links) into read-only pseudonymized JSON artifacts (zero usernames, zero raw Reddit IDs, zero URLs).
2. A slim FastAPI entrypoint (`api/index.py`) serves the interactive Dusk / Daylight Studio with GZip + CDN caching (`11.8×` payload cut) in under `10 ms` on both **Vercel** and **Docker Compose**.
3. **2,238 offline tests** and **7 automated Pipeline Integrity Checks** run in GitHub Actions on every push to verify split isolation, non-sharpening calibration (`T ≥ 1.0`), confusion-matrix reconciliation, and zero-PII hygiene.

---

## What's Next in the V6.3–V6.7 Research Track

Alongside the pinned Studio release (`365` threads / `3,557` comments), the experimental research track scales zero-leakage coverage to **`1,824` real threads / `25,160` comments** under a strict **`6:1` thread-grouped split (`7-fold` CV)**, where 4-epoch LLRD `10×` WWM DAPT + nested stacking reaches **`67.31%` 7-fold OOF** and Feature-Gated Hybrid Fusion outperforms sparse TF-IDF by **`+11.01` to `+15.18 pp`**.

- **Try the live studio:** [rci-ten.vercel.app/app/](https://rci-ten.vercel.app/app/)
- **Explore the full code, benchmarks & tests:** [github.com/Sohham01/RCI](https://github.com/Sohham01/RCI)
- **Portfolio case study:** [sohhamchoudhary.dev/projects/rci](https://sohhamchoudhary.dev/projects/rci)
