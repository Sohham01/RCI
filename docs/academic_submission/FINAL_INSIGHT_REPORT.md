# Deliverable 6 — Final Community Insight Report: IIM Discussions on Reddit (RCI V6.9)

> **Document ID:** `RCI-V6.9-D6` · **Navigation:** [← Deliverable 5b (Pseudocode)](./SYSTEM_PSEUDOCODE.md) · [Submission Index](./README.md) · [Evidence Ledger](../submission/EVIDENCE_LEDGER.md)  
> **Epistemic Integrity Standard:** Every analytical finding below explicitly distinguishes **Studio `v6.1.0` model-inferred corpus observations** (`n = 365` threads, `3,557` comments), **expanded `V6.5` research corpus statistics** (`1,824` threads, `25,160` comments, mostly unannotated), and **human-reviewed evaluation benchmarks** (`n = 92` frozen 5-task test, `n = 84` real LID audit, `n = 64` dev-set linking pairs, `n = 40` dev-set resolution threads, `35` BERTopic cluster reviews).

---

## Q1. What does the IIM Reddit community discuss?

**Production Studio Corpus (`365` threads, `3,557` comments across `8` public subreddits):**
- **Subreddit concentration:** `r/IIMSambalpurUG` accounts for `211` threads (`57.8%`), followed by `r/MBAIndia` (`46`, `12.6%`), `r/IIMCATPreparation` (`41`, `11.2%`), `r/CATPrep` (`18`), `r/iim_CAT` (`18`), `r/CATStudyRoom` (`15`), `r/CATpreparation` (`12`), and `r/Indian_Academia` (`4`).
- **Expanded Research Corpus Rebalancing (`V6.5`, `1,824` threads, `25,160` comments across `17` subreddits):** Broadens coverage to `r/CATpreparation` (`619` threads), `r/MBAIndia` (`283`), `r/IPMATtards` (`282`), `r/IIMSambalpurUG` (`211` = **`11.6%`**), `r/IIMCATPreparation` (`119`), `r/CATPrep` (`75`), `r/Indian_Academia` (`52`), `r/CATStudyRoom` (`47`), `r/IIMCalcutta` (`38`), and `8` smaller communities (`98`).
- **Unsupervised Topic Discovery (NMF v1 vs. BERTopic v1 on `3,459` eligible Studio comments):**
  - **Preserved NMF v1 (`10` fixed factors)** captures broad conversational buckets: general MBA/IIM discourse (`Topic 0`, `40.0%`), direct-message/inquiry clusters (`12.8%`, `11.5%`), percentile/waitlist/category queries (`10.0%`), Hinglish conversation (`9.4%`), BS DSAI vs. MPP comparisons (`2.8%`), and CFBR reach-boosting (`1.7%`).
  - **Companion BERTopic v1 (`intfloat/multilingual-e5-small`, `35` natural clusters, `38.2%` explicit `-1` outliers, `4.51 / 5.0` human coherence)** uncovers sharp operational themes hidden inside NMF's mega-cluster: **education loans & CIBIL score rejections (`BT-12`, `n=59`)**, **fee refund & registration deadlines (`BT-13`, `n=59`)**, **peer B-school comparisons (`BT-06`, `n=73`)**, **repeat CAT vs. job workex (`BT-05`, `n=74`)**, **BS DSAI vs. MPP (`BT-07`, `n=68`)**, **JEE/CAT percentile cutoffs (`BT-08`, `n=66`)**, **EWS/OBC waitlist tracking (`BT-09`/`BT-15`/`BT-20`)**, **faculty & classroom quality (`BT-16`, `n=49`)**, and **corporate internships & committees (`BT-31`, `n=28`)**.

---

## Q2. What are its major issues?

**Model-Inferred Studio Distribution across the 8 Canonical Domains (`v6.1.0`):**

| Issue Domain | Primary Threads (`n=365`) | Comments (`n=3,557`) | Share of Comments | Phase 4 Contextual Linked Solutions |
|---|---:|---:|---:|---:|
| **`administrative_communication`** *(Admissions, waitlists, portals, refunds)* | **247** (`67.7%`) | **2,128** | **59.8%** | **297** (`86` clusters) |
| **`placements`** *(SIP, final CTC, recruiters, B-school ROI)* | **72** (`19.7%`) | **1,036** | **29.1%** | **236** (`52` clusters) |
| **`financial_concerns`** *(Tuition fees, education loans, CIBIL, refunds)* | 22 (`6.0%`) | 171 | 4.8% | 134 (`39` clusters) |
| **`extracurriculars`** *(Clubs, committees, student life, gender ratio)* | 9 (`2.5%`) | 113 | 3.2% | 47 (`22` clusters) |
| **`hostel_facilities`** *(Mess hygiene/rats/insects, room rules, kettles)* | 8 (`2.2%`) | 81 | 2.3% | 13 (`10` clusters) |
| **`campus_infrastructure`** *(Location, laptops, VIMSAR hospital access)* | 4 (`1.1%`) | 20 | 0.6% | 33 (`23` clusters) |
| **`curriculum_teaching`** *(BS DSAI/MPP rigor, faculty, Executive MBA)* | 3 (`0.8%`) | 8* | 0.2%* | 150 (`39` clusters)* |
| **`academic_workload`** *(Exam/CAT prep stress, coursework load)* | 0* | 0* | 0.0%* | 41 (`11` clusters)* |

*\*Data-Transparency Note:* `curriculum_teaching` and `academic_workload` rarely appear as the *primary thread-level* `issue_key`, yet multi-label comment-level classification identifies `150` curriculum-linked solutions and `41` academic-workload-linked solutions inside broader AMA and comparison threads. Together, **admissions/administrative communication (`59.8%`)** and **placements (`29.1%`)** account for **`88.9%`** of Studio discussion volume.

---

## Q3. What emotions and attitudes accompany them?

**Model-Inferred Sentiment & Multi-Label Emotion Profile (`n = 3,557` Studio comments):**
- **Sentiment (single-label, MuRIL-DAPT-WWM):** `55.3%` **Neutral** (`1,966`), `24.2%` **Negative** (`860`), and `20.6%` **Positive** (`731`).
- **Emotions (multi-label, `2,931` tags):** `curiosity` (`1,075`, `30.2%`), `frustration` (`804`, `22.6%`), `stress` (`366`, `10.3%`), `hope` (`274`, `7.7%`), `gratitude` (`210`, `5.9%`), and `confidence` (`202`, `5.7%`).
- **Critical Sociolinguistic Discovery (Language × Affect):** English comments (`n = 2,898`) are **`23.7%` negative** with `curiosity` leading (`930` vs. `598` frustration), whereas **Hinglish & Indic comments (`n = 340`) are `45.9%` negative — nearly double English negativity — with `frustration` (`170`, `50.0%`) as the #1 emotion.** Students systematically code-switch into Hinglish when venting about unresponsive offices or perceived scams.

---

## Q4. What experiences do students report?

- **`630` Studio comments (`17.7%`)** are classified into the canonical **`personal_experience`** role (second only to `opinion` at `1,403` / `39.4%`).
- Recurring firsthand narratives documented across anonymized threads include:
  - **Alumni balanced campus accounts** (`cmt_00064`, `post_0013`: detailing realistic `13–14 LPA` averages, SIP vs. final placement recovery, edible mess food, and club/case-competition experience).
  - **Alternative B-school outcomes** (`cmt_00066`, `post_0014`: choosing NIBM Pune finance; `cmt_01028`, `post_0104`: converting BLACKI at age 28).
  - **Administrative unresponsiveness** (`post_0150`, `post_0151`, `post_0182`, `post_0299`, `post_0319`: unanswered admissions phones and unacknowledged withdrawal/refund emails).
  - **Mess hygiene & campus living shocks** (`post_0322`, `post_0362`, `post_0363`: mess food complaints alongside hostel workarounds like electric kettles in `post_0194`).

---

## Q5. Does the community provide solutions?

**Yes — peer problem-solving is substantial, but must be strictly separated from verified resolution:**
- **Canonical Response Breakdown (`3,557` comments, locked 6-class taxonomy):** `opinion` `1,403` (`39.4%`), `personal_experience` `630` (`17.7%`), `agreement` `515` (`14.5%`), **`solution` `369` (`10.4%`)**, **`advice` `344` (`9.7%`)**, and `counterargument` `296` (`8.3%`).
- **Actionable Density:** **`20.0%` of replies (`713 / 3,557`)** give advice or a solution, and Phase 4 links **`951` high-confidence issue–solution edges** (`1,392` evaluated candidates, `268` dismissive candidates penalized) across `282` clusters and `196` threads.
- **Yet Verified Outcomes Remain Scarce:** Under the served Phase 5 Explainable Resolution Engine, **`162` threads (`44.4%`) are `proposed_only`**, while only **`12` threads (`3.3%`)** contain explicit `reported_success`.

---

## Q6. What solutions or advice are most common?

**Top Recurring Actionable Solution Clusters Discovered by Phase 4 (`282` Semantic Clusters):**
1. **Admissions & Refunds (`297` linked solutions, `86` clusters):** Citing **AICTE 15-day full-refund guidelines** (`cmt_00014`/`cmt_00016`), checking portal/Vercel trackers (`cmt_00455`), benchmarking historical category waitlist movement (`cmt_00023`), and joining admitted-batch WhatsApp/Discord groups (`cmt_01507`).
2. **Placements & Career Strategy (`236` linked solutions, `52` clusters):** Auditing alumni `"Open to Work"` profiles on LinkedIn (`cmt_00334`), comparing Tier-2/1.5 peers (`IMI Delhi`, `BITSOM`, `NIBM Pune`, `TAPMI`, `cmt_00369`/`cmt_00787`), repeating CAT with work experience (`cmt_00550`/`cmt_01073`), and pursuing live projects/PORs (`cmt_00277`).
3. **Financial & Loans (`134` linked solutions, `39` clusters):** Comparing bank/NBFC CIBIL rules, exploring merit financial aid (`cmt_00809`), and exercising AICTE withdrawal deadlines.
4. **Campus & Hostel Workarounds (`46` linked solutions, `33` clusters):** Electric kettle hostel rules (`cmt_02059`), campus Discord laptop guides (`cmt_02194`), and nearby VIMSAR hospital (`2 km`, `cmt_00072`).

---

## Q7. Which issues appear unresolved?

**Served Phase 5 Explainable Unresolved-Issue Audit (`365` Studio threads; `12 / 34 / 162 / 157`; experimental V6.3 timestamp-corrected re-run: `12 / 55 / 147 / 151`):**

| Issue Domain | Verdict *(Studio v6.1.0)* | Threads | `reported_success` | `reported_pending` | `proposed_only` | `insufficient_evidence` | Contradictory Threads |
|---|---|---:|---:|---:|---:|---:|---:|
| **`administrative_communication`** | **Unresolved** | 247 | 9 (`3.6%`) | **30** | 90 | 118 | **12** |
| **`hostel_facilities`** | **Unresolved** | 8 | 0 (`0.0%`) | 0 | 5 | 3 | 0 |
| **`placements`** | **Partially Resolved** | 72 | 1 (`1.4%`) | 2 | 51 | 18 | **12** |
| **`financial_concerns`** | **Partially Resolved** | 22 | 1 (`4.5%`) | 2 | 11 | 8 | 1 |
| **`campus_infrastructure`** | **Partially Resolved** | 4 | 0 (`0.0%`) | 0 | 4 | 0 | 0 |
| **`extracurriculars`** | **Insufficient Evidence** | 9 | 1 (`11.1%`) | 0 | 1 | 7 | 1 |
| **`curriculum_teaching`** | **Insufficient Evidence** | 3 | 0 (`0.0%`) | 0 | 0 | 3 | 0 |

- **Most Persistently Unresolved Issue:** **`administrative_communication`** (`247` threads: `30` explicitly `reported_pending`, `90` `proposed_only`, and `12` contradictory follow-ups such as `post_0185`, where `9` matched solutions with `0.92` top relevance still yield `UNRESOLVED`, `score 0.08`, after a `−0.34` contradiction penalty).
- **Structural Campus Unresolved Issue:** **`hostel_facilities`** (`0 / 8` confirmed resolutions).
- **Contested Debate Domain:** **`placements`** (`12` contradictory threads contesting median CTC and report credibility).
- *Epistemic Caveat:* High `proposed_only` rates (`44.4%`) also reflect observation-window censoring — outcomes resolved offline rarely get posted back to Reddit.

---

## Q8. How do discussions differ by topic, language and IIM?

1. **By Topic (BERTopic v1 vs. NMF v1):** Financial/loan clusters (`BT-12`, `BT-13`) and faculty anxiety (`BT-16`) carry concentrated practical/procedural discussions, whereas waitlist clusters (`BT-09`, `BT-15`, `BT-20`, `BT-33`) generate high-volume neutral queries punctuated by frustration spikes when deadlines slip.
2. **By Language Register (`Studio v6.1.0`):**
   - **English (`2,898`, `81.5%`):** **`17.7%`** solution rate, `23.7%` negative sentiment, predominantly neutral/curious structured comparisons and policy references.
   - **Hinglish & Indic (`340`, `9.6%`):** **`4.4%`** solution rate (`4×` lower than English), **`45.9%` negative sentiment** (`2×` English), `50.0%` frustration rate, distributed across `21` BERTopic themes.
   - **Terse / Undetermined (`319`, `9.0%`):** Waitlist numbers, profile scores, and emojis — cleanly abstained by LID.
   - **Research Corpus Language Scale (`25,160` comments):** `83.9%` English (`21,103`), `8.2%` Hinglish (`2,068`), `6.5%` Undetermined (`1,636`), `0.8%` Hindi (`202`), `0.5%` Bengali/Banglish (`133`), and `0.1%` Odia-English (`18`).
3. **By IIM (`19` distinct IIMs detected in Studio):**
   - **IIM Sambalpur** (`217` comment mentions, `239` thread mentions): Split between `administrative_communication` (`44.2%`) and `placements` (`43.3%`), `37.8%` negative, highest community solution rate (`28.6%`).
   - **IIM Mumbai (`35`) & IIM Sirmaur (`30`):** Led by `administrative_communication` (`57.1%` / `56.7%`).
   - **New/Peer IIMs (`IIM Jammu` `18`, `IIM Visakhapatnam` `16`, `IIM Raipur` `12`, `IIM Udaipur` `12`, `IIM Kashipur` `10`):** Led overwhelmingly by **`placements`** (`44%–100%`), with **IIM Udaipur** showing the highest positive share (`41.7%`). *(Small sample caveats apply below `20` mentions.)*

---

## Q9. How reliable are the AI predictions?

**Strictly Verified Reliability Ledger (Reconciled to `evaluation.json`, `v6_3`–`v6_8` Artifacts & [EVIDENCE_LEDGER.md](../submission/EVIDENCE_LEDGER.md)):**

| RCI Subsystem | Evaluation Scope & Size | Verified Headline Metric | Key Reliability Caveat |
|---|---|---|---|
| **Deployed `v6.1.0` 5-Task Transformers** | Frozen real test `n = 92` (`37` unseen threads, `0/44` DAPT overlap) | **`64.62%` strict 3-seed Macro F1** *(unbiased headline)* vs. `MuRIL-DAPT` `62.99%`, `LogReg` `49.91%`, `ANN` `43.62%`, `CNN` `42.09%`. Deployed `v6.1.0` (`65.59%*`, `OOF 63.05%`): **Solution `84.57%`**, **Sentiment `65.11%`**, **Emotion `61.04%`**, **Issue `60.83%`**, **Response `56.42%`**, Mean ECE `0.059`. | Compact `n = 92` test yields wide CIs on rare classes; `65.59%*` is explicitly flagged `POST-HOC`. V1 labels come from one curator (`V2` IAA check passed `0/5` gates, $\kappa \in [0.26, 0.46]$). |
| **Experimental Research Models (`V6.3–V6.8`, Not Deployed)** | 5-fold / 7-fold group CV (`n = 367`) + frozen test (`n = 92`) | XGBoost `48.57%` OOF (vs. LogReg `49.20%`); V6.6 `10×` DAPT + stacking `67.31%` OOF / `64.44%` test; V6.7 Hybrid LogReg `61.45%` OOF / `59.56%` test & Tri-MLP `64.49%` OOF / `59.36%` test; V6.8 strict per-task OOF-locked `64.12%` test & uniform 77-model blend **`68.54%` OOF / `65.47%` test**. | OOF gains shrank on the frozen `n = 92` test; none promoted to Studio pending dual-human IAA and expanded `Test-V2` (`25` blind items). |
| **Multilingual LID & Spans (Phase 2)** | Human-reviewed real audit (`n = 84`) | **`88.10%` accuracy** (baseline `78.6%`), **`95.83%` selective accuracy**, **`100.0%` script accuracy**, `95.52%` code-mix F1, `90.91%` multi-span F1. | Native-script Bengali/Odia recall unmeasurable on real audit (`0` native-script items; `117`-item blind v2 set pending). |
| **Dual Topic Discovery (NMF + BERTopic)** | `n = 3,459` Studio docs + `35`-cluster review + 7-seed stability | BERTopic v1: `35` human-reviewed topics (**`4.51/5.0` coherence**, 1 reviewer), `38.2%` unassigned (`1,320`), Diversity `0.9629`, 7-seed `mean ARI = 0.43` (`1` of `7` seeds collapsed to `2` topics). | Unstable across random seeds; therefore exploratory only while deterministic NMF v1 remains default. |
| **Contextual Issue–Solution Mapping (Phase 4)** | Dev-set (`n = 64` human-graded pairs) | Pairwise F1 **`86.57%`** (TF-IDF `80.00%`), `P@3 = 100.0%`, `MRR = 1.00`, FPR `13.33%`. | Dev-set metric (optimistic); independent `180`-pair blind v2 test pending. |
| **Explainable Resolution Engine (Phase 5)** | Dev-set (`n = 40` human-reviewed threads) | Served V6.2: **`80.0%`** 4-state acc (`82.52%` Macro F1), **`0.00%` (`0/33`) false resolution claims**, `98.51%` unresolved F1. Experimental V6.3 re-run: `82.5%` acc (`12 / 55 / 147 / 151`). | Dev-set metric; relies on in-thread self-reports; independent `120`-thread blind v2 test pending. |
| **Annotation Pipeline (`V6.9`)** | `data/annotations/human_labeled_batches_v6_9/` | `508` train-eligible labeled comments (`291` threads, `25` flagged illustrative templates, `36` adjudication, `105` split-quarantined, `0` frozen-test overlap) + `707` blind items waiting for 2 annotators each. | Not yet double-annotated and not yet used by deployed Studio models. |
