# TrustRAG-Multi — Design Document

This is the single source for the ideas behind the project: the motivation, the research questions, the architecture,
all the mathematics, the evaluation protocol and the known limitations. The README is the short entry point; when the two
differ, this file is authoritative.

**Status:** work in progress. Sections marked *(Phase 2)* or *(Phase 3)* describe planned work that is **not implemented yet**, except Sections 6.1 and 6.2 (stages 5 and 6), which are implemented and tested offline but not yet run on real models.

## Contents

1. [The idea in simple words](#1-the-idea-in-simple-words)
2. [Overarching research question](#2-overarching-research-question)
3. [Research questions](#3-research-questions)
4. [Architecture](#4-architecture)
5. [Theory and mathematics](#5-theory-and-mathematics)
6. [Evidence grounding and claim verification](#6-evidence-grounding-and-claim-verification-phase-2)
7. [Data and experimental protocol](#7-data-and-experimental-protocol)
8. [Baselines](#8-baselines)
9. [Limitations and threats to validity](#9-limitations-and-threats-to-validity)
10. [Phases and status](#10-phases-and-status)
11. [Glossary](#11-glossary)
12. [References](#12-references)
13. [Robustness study](#13-robustness-study)

---

## 1. The idea in simple words

Imagine asking a very well-read friend a question about a long report. The friend answers confidently, but you cannot
tell whether the answer comes from the report or is just a good guess. Today's AI assistants have the same problem. They
can sound sure while being wrong, and they rarely show where in the document the answer came from.

A **retrieval-augmented generation (RAG)** system tries to fix part of this. Before answering, it *looks up* the relevant
pieces of the documents and writes its answer from them. But reports are not only text. They contain **tables, figures
and scanned pages**, and a system that only reads the text misses a lot. Even when it finds good material, it can still
write something the material does not support, and it never says "I'm not sure".

TrustRAG-Multi studies how to make such a system **trustworthy**. It does this in four steps:

1. **Find the right evidence**, including tables and figures, and measure how well it was found.
2. **Tie every statement of the answer to a piece of evidence**, so a reader can check it.
3. **Estimate how much the answer can be trusted**, and test whether that estimate is honest. When the system says
   "80% sure", it should be right about 80% of the time. This is called *calibration*.
4. **Abstain when it should.** If the estimated trust is too low, the system says "I don't know" rather than guessing.
   We also test what happens when the system meets a *different kind of document* than it was tuned on, such as moving
   from scientific papers to financial reports.

The project is both a working system and a set of experiments. Most of the effort goes into **measuring honestly**, not
into building the biggest model.

---

## 2. Overarching research question

> **Can multimodal retrieval and evidence-aware generation improve the factual reliability and verifiability of RAG
> systems for complex documents, and can the system estimate when its answers should not be trusted?**

The first half is addressed by RQ1–RQ2 (retrieval and evidence). The second half is addressed by RQ3–RQ6 (confidence,
calibration, abstention and distribution shift).

**Area:** RAG, multimodal document intelligence, retrieval, evaluation, uncertainty quantification, calibration,
trustworthy AI.

---

## 3. Research questions

| RQ | Question | Comparison | Main metrics |
|---|---|---|---|
| **RQ1** | Does multimodal retrieval improve evidence recall over text-only RAG? | Text-only index vs. index with text + tables + figures | Citation recall (project definition: share of the needed gold evidence that was retrieved), broken down by evidence type |
| **RQ2** | Does hybrid retrieval improve evidence coverage compared with dense retrieval? | Dense vs. BM25 vs. normalized convex combination vs. RRF, each with and without the reranker | Citation recall (retrieval side) and evidence coverage (answer side) |
| **RQ3** | Can retrieval/evidence signals predict answer correctness? | Single signals vs. UR-RAG-style closed-form fusion vs. learned calibrator; ablation with and without evidence coverage | AUROC for correct vs. incorrect, with correctness scored against gold answers |
| **RQ4** | Does calibration improve selective answering? | Uncalibrated vs. Platt/isotonic-calibrated confidence | ECE, Brier score, reliability diagrams, risk–coverage curve / AURC |
| **RQ5** | Does abstention reduce hallucination at an acceptable coverage level? | Fixed thresholds vs. conformal risk-controlled threshold | Unsupported-claim rate and error rate at the target risk, coverage achieved |
| **RQ6** | How does performance change under distribution shift? | In-domain vs. cross-domain (e.g., calibrate on scientific, test on financial), plus shifts in evidence type and OCR quality | Change in ECE, AURC and realized risk vs. target risk under shift |

**Design decisions behind the table**

* **RQ2.** Hybrid retrieval acts on *what gets retrieved*. Evidence coverage is measured on the *answer*, so the generator
  sits in between. Citation recall is the main metric and evidence coverage is the downstream one; otherwise a change in
  coverage cannot be attributed to retrieval.
* **RQ4 vs RQ5.** RQ4 asks whether confidence ranks and calibrates answers well across all coverage levels. RQ5 asks
  whether a *chosen operating point* actually stays at the target risk. RQ5's fixed-vs-conformal comparison keeps it from
  repeating RQ4.
* **RQ6 × evidence type** (how calibration behaves when evidence comes from tables, figures or scans, and when the
  document domain shifts) is the angle that the four calibration papers reviewed so far do not cover (Section 9 explains
  the caveat on novelty).

---

## 4. Architecture

```
Documents (PDF, scans, tables, figures, slides)
        │
        ▼
[1] Ingestion — PyMuPDF / Docling, OCR
        │   text chunks · tables (structure + caption + context, linearized)
        │   figures (image + caption + context + generated description)
        ▼
[2] Structured document store — every unit has a stable evidence ID
        │   (doc / page / element / evidence type) → enables click-through to source
        ▼
[3] Retrieval — dense + BM25; fusion: normalized convex combination | RRF (ablation)
        ▼
[4] Cross-encoder reranker
        ▼
[5] Evidence selection — dedupe, keep figure/table with caption + context,
        │   assemble a bounded evidence set E with IDs
        ▼
┌─────────────── EVIDENCE GROUNDING ───────────────┐
│ [6] Grounded generation — pluggable LLM            │
│     output = list of claims; each claim must cite  │
│     evidence IDs from E (IDs outside E rejected)   │
│ [7] Claim verification                             │
│     LLM splits answer into atomic claims →         │
│     NLI / AlignScore-type verifier (main),         │
│     LLM judge (second); validated on ~150–200      │
│     hand-labelled pairs                            │
│ [8] Grounding resolution                           │
│     unsupported claims → flagged in output         │
│     (removal or regeneration = ablation option)    │
│     record per claim: {claim, evidence IDs,        │
│     supported?, support score}                     │
│     → evidence coverage, citation precision        │
└────────────────────────────────────────────────────┘
        ▼
[9] Confidence — retrieval score, reranker score, evidence coverage,
        │   answer–evidence agreement, self-consistency
        │   estimators: UR-RAG-style fusion (baseline) | learned calibrator
        │   calibration: Platt / isotonic
        ▼
[10] Abstention — conformal risk-controlled threshold
        ▼
Answer + claim-level citations (click-through) + confidence | abstain

Evaluation harness: baselines A/B, citation recall (retrieved ∩ gold-needed / gold-needed),
citation precision, evidence coverage, AUROC, ECE, Brier, AURC, per-evidence-type and
scientific → financial shift splits. Data: QASPER (scientific), FinQA/TAT-QA (financial),
+ small hand-built Level 4–5 stress set. Compute: Google Colab.
```

**Stage notes**

| Stage | What it does | Phase | Status |
|---|---|---|---|
| 1 Ingestion | Turns PDFs or dataset records into evidence units. Tables are linearized row by row. Figures currently carry their caption only. | 1 (captions), 2 (content) | built |
| 2 Document store | Holds units with stable IDs, so citations, gold labels and click-through share one identifier. | 1 | built |
| 3 Retrieval | BM25, dense bi-encoder, normalized convex fusion, RRF. | 1 | built |
| 4 Reranker | Cross-encoder re-scores the top candidates. | 1 | built |
| 5 Evidence selection | Deduplicates and assembles the bounded evidence set the generator may use. | 2 | planned |
| 6 Grounded generation | Pluggable LLM answers as a list of claims that cite evidence IDs; IDs outside the evidence set are rejected. | 2 | planned |
| 7 Claim verification | Atomic claim splitting, NLI-style verifier plus LLM judge, validated against human labels. | 2 | planned |
| 8 Grounding resolution | Unsupported claims are flagged (removal or regeneration are ablations); a per-claim record is stored. | 2 | planned |
| 9 Confidence | Feature-based estimators, then calibration. | 3 | planned |
| 10 Abstention | Conformal risk-controlled threshold. | 3 | planned |

Flagging unsupported claims is the default; removal and regeneration are ablations. Removing claims makes coverage look
better at the cost of completeness, and the comparison is itself a result for RQ5.

---

## 5. Theory and mathematics

### 5.1 Notation

* $q$: a question. $\mathcal{U}$: the set of evidence units (text paragraphs, table units, figure units).
* $\mathcal{D}(q) \subseteq \mathcal{U}$: the retrieval scope of $q$ (the units of the paper the question is about, in QASPER).
* $S_r(u,q)$: the score of unit $u$ from retriever $r \in \lbrace \text{dense}, \text{BM25} \rbrace$.
* $G_a(q)$: the gold evidence set (unit IDs) of annotator $a$. Annotators disagree, so metrics are computed per annotator
  and the maximum is taken (the QASPER convention). Questions with no gold evidence are excluded from retrieval metrics.
* $R_k(q)$: the top-$k$ retrieved unit IDs.

### 5.2 BM25 (sparse retrieval)

$$
S_{\text{BM25}}(u,q)=\sum_{t\in q} c_q(t)\cdot \mathrm{IDF}(t)\cdot
\frac{\mathrm{tf}(t,u)\,(k_1+1)}{\mathrm{tf}(t,u)+k_1\left(1-b+b\,\frac{|u|}{\mathrm{avgdl}}\right)},
\qquad
\mathrm{IDF}(t)=\ln\!\left(1+\frac{N-\mathrm{df}(t)+0.5}{\mathrm{df}(t)+0.5}\right)
$$

with $k_1=1.2$, $b=0.75$, $c_q(t)$ the count of term $t$ in the query, and $N$, $\mathrm{df}$, $\mathrm{avgdl}$ computed over
the **whole store** and reused for every scope. This is more stable than recomputing IDF over one paper's few dozen units.
The IDF form is non-negative. Tokens are lower-cased alphanumerics with a fixed English stop-word list.

### 5.3 Dense retrieval

A bi-encoder $e(\cdot)$ maps text to an L2-normalized vector, so the score is cosine similarity:

$$
S_{\text{dense}}(u,q)=e(q)^\top e(u).
$$

The model authors' prefixes are applied (e5: `query: ` / `passage: `; BGE-en: the retrieval instruction on queries only).

### 5.4 Hybrid score: normalized convex combination

Raw BM25 scores are unbounded while cosine scores lie in $[-1,1]$, so adding them mixes scales and makes the weight
$\alpha$ mostly reflect the scale difference. The fix is to score a shared candidate pool and normalize within it.

Candidate pool (default $k=50$):

$$
C_q=\text{Top-}k_{\text{dense}}(q)\;\cup\;\text{Top-}k_{\text{BM25}}(q).
$$

Min–max normalization of each retriever over the pool ($\epsilon=10^{-12}$):

$$
\tilde S_r(u,q)=\frac{S_r(u,q)-\min_{u'\in C_q}S_r(u',q)}{\max_{u'\in C_q}S_r(u',q)-\min_{u'\in C_q}S_r(u',q)+\epsilon}
$$

Hybrid score, with $\alpha$ tuned on a tuning split:

$$
\mathrm{Score}(u,q)=\alpha\,\tilde S_{\text{dense}}(u,q)+(1-\alpha)\,\tilde S_{\text{BM25}}(u,q),\qquad \alpha\in[0,1].
$$

**Implementation notes (deviations from the first formula we wrote down).**

* An earlier draft set $\tilde S_r=0$ for a candidate not in retriever $r$'s own top-$k$. The implementation instead has
  **both retrievers score every candidate in the pool**, so no artificial zero is introduced.
* Units outside the pool are appended after it, ordered by RRF over the whole scope, so every ranking covers the whole
  scope (needed for recall@k at large $k$). They carry no fused score.
* **Tie-breaking for $\alpha$.** When several $\alpha$ tie for the best tuning score, the one closest to $0.5$ is chosen
  (the smaller of two equally balanced values). Otherwise a plateau would silently collapse the hybrid into a single
  retriever.

### 5.5 Reciprocal rank fusion (RRF), an ablation

$$
\mathrm{RRF}(u,q)=\sum_{r}\frac{1}{k_{\text{rrf}}+\mathrm{rank}_r(u,q)},\qquad k_{\text{rrf}}=60,
$$

with ranks taken over the full retrieval scope. RRF uses ranks, not scores, so it needs no normalization and has no tuned
weight (Cormack et al., 2009). Comparing it with the convex combination is part of RQ2.

### 5.6 Cross-encoder reranker

A cross-encoder reads the pair $(q,u)$ jointly and outputs a relevance score $s_{\text{CE}}(q,u)$. The top
$m=30$ first-stage candidates are re-ordered by this score; the rest keep their first-stage order. Scores are cached per
(question, unit, text hash).

### 5.7 Retrieval metrics

With $A(q)$ the annotators whose gold set is non-empty:

$$
\mathrm{CitationRecall@}k(q)=\max_{a\in A(q)}\frac{|R_k(q)\cap G_a(q)|}{|G_a(q)|}
$$

This is the **project's definition of citation recall** (retrieval side): the share of the needed gold evidence that was
retrieved. Further metrics:

$$
\mathrm{FullRecall@}k=\mathbb{1}\big[\exists a:\;G_a\subseteq R_k\big],\qquad
\mathrm{Hit@}k=\mathbb{1}\big[\exists a:\;R_k\cap G_a\neq\emptyset\big],
$$

$$
\mathrm{MRR}=\frac{1}{\mathrm{rank}\text{ of the first unit in }\bigcup_a G_a},\qquad
\mathrm{nDCG@}k=\max_{a}\frac{\mathrm{DCG@}k(G_a)}{\mathrm{IDCG@}k(G_a)}
$$

with binary gains and $\mathrm{DCG@}k=\sum_{i\le k}\mathrm{gain}_i/\log_2(i+1)$. **Per-type recall** restricts the gold set
to units of one evidence type (text, table, figure), using only annotators whose gold set contains that type.

### 5.8 Statistical testing: paired bootstrap

To compare configurations A and B on the same questions, let $d_i=m_B(q_i)-m_A(q_i)$. Resample questions with
replacement ($10{,}000$ times), take the mean of $d$ in each resample, and report the percentile 95% interval and the
two-sided bootstrap $p$-value $2\min\lbrace P(\bar d^\ast\le0),P(\bar d^\ast\ge0) \rbrace$ (capped at 1). Pairs with a NaN are dropped
(Efron, 1979).

### 5.9 Grounding metrics *(Phase 2)*

An answer is split into atomic claims $c_1,\dots,c_m$, each citing a set of evidence units $E(c_j)$. A verifier decides
whether a unit supports a claim. A claim is **supported** if at least one of its cited units supports it.

$$
\mathrm{EvidenceCoverage}=\frac{|\lbrace j:\ c_j\text{ supported} \rbrace|}{m},
\qquad
\mathrm{CitationPrecision}=\frac{|\lbrace (c,e):\ e\in E(c),\ e\text{ supports }c \rbrace|}{|\lbrace (c,e):\ e\in E(c) \rbrace|}.
$$

> **Terminology note.** In this project "citation recall" is the *retrieval-side* quantity in Section 5.7. To my
> understanding, the ALCE benchmark (Gao et al., 2023) uses the same words for something different (whether a generated
> statement is fully supported by the passages it cites). Please check this before comparing numbers with that paper.

### 5.10 Confidence signals and estimators *(Phase 3)*

For each question, a feature vector collects measurable signals:

$$
x(q)=\big[\text{retrieval score},\ \text{reranker score},\ \text{evidence coverage},\ \text{answer–evidence agreement},\ \text{self-consistency}\big].
$$

Correctness $y\in\lbrace 0,1 \rbrace$ is always scored against the **gold answer**, never against evidence coverage, so the
confidence model does not predict its own input. Estimators compared for RQ3:

1. single signals;
2. a fixed-weight closed-form fusion of the signals, in the spirit of UR-RAG (Mittal et al., 2026), used as a baseline
   (the exact form is to be taken from that paper);
3. a learned calibrator, with logistic regression $\hat c=\sigma(w^\top x+b)$ as the baseline learned model (model class
   to be fixed in Phase 3).

A **feature ablation** (with vs. without evidence coverage, and each signal alone) shows how much of the confidence signal
comes from evidence grounding and how much from retrieval or consistency. Discrimination is measured with AUROC.

### 5.11 Calibration *(Phase 3)*

Post-hoc calibration maps a raw score $s$ to a probability.

* **Platt scaling** (Platt, 1999): $\hat p=\sigma(a\,s+b)$, with $a,b$ fitted by logistic regression.
* **Isotonic regression** (Zadrozny & Elkan, 2002): the monotone non-decreasing $f$ minimizing $\sum_i (y_i-f(s_i))^2$.

Calibration quality, with $M$ equal-width bins $B_1,\dots,B_M$:

$$
\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{n}\,\big|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\big|,
\qquad
\mathrm{Brier}=\frac{1}{n}\sum_{i=1}^{n}(\hat p_i-y_i)^2 .
$$

Reliability diagrams plot $\mathrm{acc}(B_m)$ against $\mathrm{conf}(B_m)$ (Guo et al., 2017; Naeini et al., 2015; Brier, 1950).
ECE depends on the binning, so the bin count is reported and a bin-free check is added.

### 5.12 Selective prediction and abstention *(Phase 3)*

The system answers when its confidence reaches a threshold $\tau$ and abstains otherwise:

$$
\mathrm{Coverage}(\tau)=P(\hat c\ge\tau),\qquad
\mathrm{Risk}(\tau)=P(\text{answer wrong}\mid\hat c\ge\tau).
$$

The **risk–coverage curve** plots $\mathrm{Risk}(\tau)$ against $\mathrm{Coverage}(\tau)$ as $\tau$ varies; **AURC** is the
area under it (lower is better; Geifman & El-Yaniv, 2017).

The first proposal used **fixed thresholds** (answer above 0.8, answer with a warning between 0.5 and 0.8, abstain below
0.5). These numbers are arbitrary, so they serve as the baseline for RQ5.

### 5.13 Conformal risk-controlled threshold *(Phase 3)*

Conformal risk control (Angelopoulos et al., 2022) picks the threshold from calibration data so that an expected loss
stays below a target level $\alpha$. Take the loss for calibration example $i$

$$
L_i(\tau)=\mathbb{1}\big[\hat c_i\ge\tau\ \wedge\ y_i=0\big]\in[0,1],
$$

which is non-increasing in $\tau$. With $\hat R_n(\tau)=\frac1n\sum_{i=1}^n L_i(\tau)$, choose

$$
\hat\tau=\inf\Big\lbrace \tau:\ \tfrac{n}{n+1}\hat R_n(\tau)+\tfrac{1}{n+1}\le\alpha\Big\rbrace.
$$

If calibration and test data are exchangeable, then $\mathbb{E}[L_{n+1}(\hat\tau)]\le\alpha$.

**Two caveats that matter for this project.**

1. This loss controls the *joint* rate $P(\text{answered and wrong})$, not the *conditional* error rate among answered
   questions that Section 5.12 calls risk. Which of the two to control, and how to control the conditional version, is a
   Phase 3 decision.
2. The guarantee needs exchangeability. Under a **domain shift** it does not hold, and that is exactly what RQ6 measures.

### 5.14 Distribution shift *(Phase 3)*

Calibrate on a source domain $S$ (e.g., scientific) and evaluate on a target domain $T$ (e.g., financial):

$$
\Delta\mathrm{ECE}=\mathrm{ECE}_T-\mathrm{ECE}_S,\qquad
\Delta\mathrm{AURC}=\mathrm{AURC}_T-\mathrm{AURC}_S,\qquad
\text{realized risk }R_T(\hat\tau_S)\ \text{ vs. target }\alpha .
$$

The same comparison is made along other shift axes: evidence type (text → table → figure) and OCR quality.

---

## 6. Evidence grounding and claim verification *(Phase 2)*

Every grounding metric depends on one decision: **how to decide that evidence supports a claim.** The plan has four parts.

1. **Claim splitting.** An LLM breaks each answer into atomic claims (one checkable fact each), as in FActScore
   (Min et al., 2023).
2. **Main verifier.** An NLI or factual-consistency model (e.g., an AlignScore-type model, Zha et al., 2023, or an NLI model
   fine-tuned on MNLI). It is cheap, deterministic and fits on Colab. Exact model IDs must be checked before use.
3. **Second verifier.** An LLM judge, reported *next to* the NLI model, not in place of it.
4. **Validation.** About 150–200 claim–evidence pairs are labelled by hand, and each verifier's agreement with those labels is
   reported. This step is what makes the grounding metrics trustworthy.

### 6.1 Stage 5 — evidence selection (implemented, Delivery 2a)

The evidence set E for a question is built from the reranked list by `trustrag.grounding.evidence.select_evidence`:

1. walk the list in rank order; skip units with no text, and units whose normalised text equals, or whose token set overlaps with Jaccard similarity ≥ 0.9, a unit already kept;
2. cut a unit longer than `max_words_per_unit` (200) and stop at `max_units` (8) or `max_total_words` (1,200); cut units are marked;
3. tag the kept units `E1 … En` in rank order;
4. for a table or figure, attach the last `context_words` (60) words of the nearest preceding text unit of the same document as *context*. The context belongs to the unit's tag. For verification (stage 7) the evidence of a tag is its own text **plus** its context.

The limits are design choices, set before any result and not tuned. Short tags are used because language models copy `E3` reliably and `d12-p3-l4` unreliably; the tag-to-unit map is stored with every evidence set, so a citation is always traceable to a unit id.

### 6.2 Stage 6 — grounded generation (implemented, Delivery 2a)

The prompt (`gen-v1`) shows E and the question and asks for one JSON object `{"answer", "claims": [{"text", "evidence": [tags]}], "enough_evidence"}`. Decoding is greedy. The parser (`parse_output`):

* maps each cited tag to a unit id and **rejects tags that are not in E** (kept in the record as `invalid_tags`, counted);
* keeps a claim that cites nothing and flags it by its empty `cites` list, so stage 8 can count it as unsupported instead of losing it;
* falls back to one claim per line if the reply is not valid JSON (`parse_status = "fallback"`), and records `"failed"` when nothing can be read.

Claims produced here may be compound; **stage 7 splits them into atomic claims** before verification, as planned. Quantities that need no verifier and are reported in Delivery 2a: reply parse rates, `uncited_claim_rate`, `invalid_tag_rate`, `gold_in_E` (the citation recall of E against gold evidence, by unit type) and `cited_in_gold` (share of cited units that are gold units; this is *not* citation precision, because a non-gold unit can still support a claim).

**Naming.** The ALCE benchmark (reference 8; Gao, Yen, Yu and Chen, arXiv 2305.14627) uses "citation recall" and "citation precision" for claim-level support measured by an entailment model. In this project "citation recall" is the retrieval-side share of gold evidence retrieved (Section 5). The Phase 2 answer-side quantities are therefore named **evidence coverage** and **citation precision**, and are defined with stage 7.

NLI models are trained on sentence pairs, so tables must be linearized into text first. For figures, the evidence is a
caption plus a model-generated description, so a figure-backed claim is only as reliable as that description.
**Support rates are therefore reported separately for text, table and figure evidence.** That breakdown is one of the more
interesting results the project could produce.

---

## 7. Data and experimental protocol

| Item | Choice |
|---|---|
| Scientific domain | **QASPER** (Dasigi et al., 2021): questions over NLP papers with annotated gold evidence including figures and tables. Licensed CC BY 4.0 (to be verified against the dataset card). |
| Financial domain *(Phase 2)* | FinQA or TAT-QA (financial reports with tables). Licences and exact evidence annotations to be checked before use. |
| Stress set *(Phase 3)* | Small hand-built set (about 50–100 questions) of Level 4–5 difficulty (cross-document reasoning, conflicting evidence). Used as a stress test, **not** as calibration training data. |
| Splits | QASPER **train** (300 sampled papers): choose the dense encoder and $\alpha$. QASPER **test**: report results. QASPER **validation**: held out as the calibration set for Phase 3. |
| Scope | Within the paper the question is about (QASPER's setting). Corpus-scope retrieval is implemented but not used in Phase 1. |
| Gold evidence | Annotators' evidence strings (paragraphs, figure and table captions) are matched to units by normalized text. On the real data every non-heading string maps exactly (0 failures on train, validation and test). About 4% of the strings are **section headings** that annotators marked as evidence (e.g. `Experiments ::: Datasets`). These are *not* gold by default: a heading carries no answer content, and as retrieval units headings are distractors (BM25, test split: recall@5 falls by 0.030 on the other questions, 95% CI [0.021, 0.040]). They are counted separately and listed per question in `meta["heading_evidence"]`; `include_headings=True` switches to the alternative. `scripts/audit_qasper_mapping.py` reproduces the numbers. |
| Labels | Correctness labels come for free from gold answers. Only the claim–evidence validation set and the stress set need hand labelling. |
| Reproducibility | Fixed seed (13), cached embeddings and scores, atomic checkpoints, run keys that include configuration, retriever signature and question set. |

Selection uses only the tuning split. The test split is evaluated once per configuration.

---

## 8. Baselines

* **Baseline A — naive vector RAG:** dense retrieval over a text-only index.
* **Baseline B — hybrid RAG:** BM25 + dense, cross-encoder reranker, text-only index.
* **TrustRAG-Multi:** the full pipeline of Section 4 (in Phase 1: hybrid + reranker over a text + table + figure index).
* **Confidence baselines (Phase 3):** UR-RAG-style closed-form fusion and a logistic learned-fusion model.

---

## 9. Limitations and threats to validity

* **RQ1 is partly true by construction in Phase 1.** QASPER provides table and figure *captions*, not their content, and a
  text-only index cannot contain a float unit at all. On questions that need a table or figure, part of the gap is
  therefore guaranteed. The informative quantities are how large the share of non-textual evidence is and whether adding
  float units hurts *text*-evidence recall. Real table content and figure descriptions arrive in Phase 2.
* **Heading evidence is left out of the gold set.** On the test split 89 of the 1,372 questions with at least one answerable
  annotation cite a section heading; 108 annotator evidence sets contain one, 105 of them next to real paragraphs or floats, which
  are then scored on the paragraphs only (a slightly easier target). One question cites only headings and drops out of the
  retrieval metrics. The cost of the alternative (headings as units) was measured for BM25 only; the dense and reranked
  pipelines were not tested with headings.
* **Evidence coverage is both an outcome and a feature.** It is reported as an outcome (Section 5.9) and used as an input to
  the confidence model (Section 5.10). Correctness is scored against gold answers, and the feature ablation separates the
  two roles.
* **Novelty is not established.** RQ1–RQ5 are individually well covered by prior work (citation evaluation, RAG
  evaluation, selective prediction and abstention, multimodal document QA). RQ6 crossed with evidence type looks open
  against the four calibration papers reviewed so far, but **no systematic literature search has been done yet**, and one
  is required before any paper claim.
* **LLM-judge dependence.** Grounding metrics depend on the verifier. The human-validation step and the NLI-plus-judge
  design limit, but do not remove, this risk.
* **Questions are not independent.** Several questions come from the same paper, so the question-level bootstrap can be
  optimistic. A paper-level (cluster) bootstrap is a planned check.
* **Multiple comparisons.** Many configurations are compared and no correction is applied; report intervals, not only
  significance.
* **Labelling cost.** Per-domain calibration testing needs enough questions per domain (hundreds is a rough guess, not
  a computed requirement).
* **Compute.** Parsing, a cross-encoder, several embedding models and self-consistency sampling (multiple generations per
  question) are costly; everything runs on Colab, and self-consistency multiplies the cost of each experiment.
* **Parser limits.** The PDF parser does not detect charts drawn as vector graphics (their captions are still found as
  text), scanned pages need OCR first, tables rely on ruling lines or text alignment, and a paragraph that continues in
  the next column or page becomes two units. It was checked on one LaTeX two-column paper and one synthetic PDF, not on a
  range of producers or languages.
* **Single real run so far.** Phase 1 has been run once on real QASPER with real models (see the README's *Phase 1
  results*); the generation, verification and trust stages have not been built yet and are tested offline only.

---

## 10. Phases and status

| Phase | Scope | Stages | RQs | Status |
|---|---|---|---|---|
| **1 · Multimodal evidence retrieval** | Ingestion, document store, BM25 / dense / hybrid retrieval, reranker, retrieval evaluation harness, baselines A/B (retrieval side) | 1–4 | RQ1 (captions), RQ2 (retrieval side) | implemented; real-data run pending |
| **2 · Evidence grounding** | Evidence selection, grounded generation, claim splitting and verification, grounding resolution, human-label validation, financial domain, table bodies and figure descriptions | 5–8 | RQ1 (content), RQ2 (coverage) | in progress: 2a (stages 5–6) written and tested offline, not yet run; 2b, 2c planned |
| **3 · Trust layer** | Confidence features and estimators, calibration, conformal abstention, distribution-shift experiments, stress set, minimal Streamlit demo | 9–10 | RQ3–RQ6 | planned |

A biomedical version (PubMed papers, trial reports, tables) is a possible later extension.

---

## 11. Glossary

* **RAG (retrieval-augmented generation):** answer a question by first retrieving relevant pieces of documents, then
  writing the answer from them.
* **Evidence unit:** the smallest retrievable and citable piece (a paragraph, a table, a figure with its caption).
* **Gold evidence:** the pieces that human annotators marked as needed to answer a question.
* **Embedding / dense retrieval:** representing text as a vector so that similar meanings are close together.
* **BM25 / sparse retrieval:** classic keyword matching that scores units by how rare and frequent the query words are.
* **Reranker (cross-encoder):** a slower, more careful model that re-reads the top candidates together with the question.
* **Hallucination:** a statement not supported by the evidence.
* **Claim:** one checkable fact inside an answer.
* **Calibration:** agreement between stated confidence and actual accuracy.
* **ECE / Brier score:** two numbers that summarize how well confidence matches accuracy.
* **Abstention:** the system declines to answer.
* **Risk–coverage curve:** error rate among answered questions versus the share of questions answered.
* **Conformal risk control:** a method that picks a threshold from calibration data so that the error rate stays below a target.
* **Distribution shift:** the test documents differ in kind from those used to tune or calibrate the system.

---

## 12. References

References were checked against OpenAlex (title, authors, year and DOI or arXiv identifier).

**Data, retrieval and models**

1. P. Dasigi, K. Lo, I. Beltagy, A. Cohan, N. A. Smith, M. Gardner. *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers.* NAACL 2021. DOI: 10.18653/v1/2021.naacl-main.365
2. S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 2009. DOI: 10.1561/1500000019
3. G. V. Cormack, C. L. A. Clarke, S. Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009. DOI: 10.1145/1571941.1572114
4. N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP-IJCNLP 2019. DOI: 10.18653/v1/D19-1410
5. R. Nogueira, K. Cho. *Passage Re-ranking with BERT.* arXiv:1901.04085, 2019.
6. L. Wang et al. *Text Embeddings by Weakly-Supervised Contrastive Pre-training* (E5). arXiv:2212.03533, 2022.
7. S. Xiao et al. *C-Pack: Packed Resources For General Chinese Embeddings* (BGE). SIGIR 2024. DOI: 10.1145/3626772.3657878

**Grounding and evaluation**

8. T. Gao, H. Yen, J. Yu, D. Chen. *Enabling Large Language Models to Generate Text with Citations* (ALCE). EMNLP 2023. DOI: 10.18653/v1/2023.emnlp-main.398
9. S. Min et al. *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* EMNLP 2023. DOI: 10.18653/v1/2023.emnlp-main.741
10. Y. Zha, Y. Yang, R. Li, Z. Hu. *AlignScore: Evaluating Factual Consistency with A Unified Alignment Function.* ACL 2023. DOI: 10.18653/v1/2023.acl-long.634
11. B. Efron. *Bootstrap Methods: Another Look at the Jackknife.* Annals of Statistics, 1979. DOI: 10.1214/aos/1176344552

**Calibration, selective prediction, conformal methods**

12. G. W. Brier. *Verification of Forecasts Expressed in Terms of Probability.* Monthly Weather Review, 1950. DOI: 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2
13. J. C. Platt. *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* 1999.
14. B. Zadrozny, C. Elkan. *Transforming Classifier Scores into Accurate Multiclass Probability Estimates.* KDD 2002. DOI: 10.1145/775047.775151
15. M. Pakdaman Naeini, G. Cooper, M. Hauskrecht. *Obtaining Well Calibrated Probabilities Using Bayesian Binning.* AAAI 2015. DOI: 10.1609/aaai.v29i1.9602
16. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. arXiv:1706.04599
17. Y. Geifman, R. El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017. arXiv:1705.08500
18. A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster. *Conformal Risk Control.* ICLR 2024. arXiv:2208.02814

**Calibration of RAG (the four papers this design is positioned against)**

19. G. Chen, Y. Yao, L. S. Chao, X. Liu, D. F. Wong. *SGIC: A Self-Guided Iterative Calibration Framework for RAG.* ACL 2025. DOI: 10.18653/v1/2025.acl-long.1376
20. Y.-F. Yeh, L. Tao, M. Dong, T. Huang, J. Yu, P. Torr, C. Xu. *Retrieval-Augmented Linguistic Calibration.* arXiv:2605.19344, 2026.
21. M. Kang, N. M. Gürel, N. Yu, D. Song, B. Li. *C-RAG: Certified Generation Risks for Retrieval-Augmented Language Models.* ICML 2024. arXiv:2402.03181
22. S. Mittal, M. Farag, M. Lu. *UR-RAG: Unified Risk Calibration for Retrieval-Augmented Generation.* Research Square preprint, 2026 (**not peer reviewed**). DOI: 10.21203/rs.3.rs-9985651/v1

---

## 13. Robustness study

*Status: implemented, tested offline, and run on Colab on 21 Dec 2026 (results in the README section "Robustness study"; tables in `results/robustness/`). The pre-declared primary family and Holm procedure were applied unchanged.* Code: `trustrag/evaluation/robustness.py`, `stats.py`,
`trustrag/ingestion/topographrag.py`; entry point `notebooks/03_robustness.ipynb`.

### 13.1 Question and plan

Phase 1 found Hybrid (convex) + rerank equal to Dense + rerank on QASPER with one encoder, one reranker and one tuning sample. The study asks
whether this holds for five encoders, two rerankers and a second dataset whose tables and figures carry content. The plan below was fixed before any
result was computed; deviations will be listed next to the results.

### 13.2 Per-encoder fusion weight and repeated tuning

For an encoder, the first-stage hybrid score of unit *u* for question *q* is `alpha * D(u) + (1 - alpha) * B(u)`, where D and B are the
min-max-normalised dense and BM25 scores over the candidate pool (Section 5). For each tuning question the dense and BM25 scores are computed once and
re-fused for every alpha on the grid {0, 0.1, ..., 1}, giving a matrix M[q, alpha] of citation recall@5. A tuning sample is a set of documents; its
alpha is the grid point with the highest mean of M over the sample's questions, ties going to the point nearest 0.5 (then the lower one), which is the rule
of Phase 1. Sample *i* draws its documents with `random.Random(13 + i)` from the id-sorted pool; with the 888 QASPER training papers and 300 papers per
sample, sample 0 is the Phase 1 tuning set. The alpha used on the test set is the median over the 5 samples, snapped to the grid. The test recall under every
other alpha that a sample chose is reported (first stage only). If the samples disagree strongly for an encoder, one tuning run is not reliable for it.
Because the pool of TopoGraphRAG-Bench is small (51 documents, 30 per sample), samples overlap by about 60% on average and the spread understates the uncertainty.

### 13.3 Document-level bootstrap

Questions of one document share a candidate pool and are not independent. Let a document *c* have N_c questions with per-question values summing to S_c.
Each bootstrap draw selects C documents with replacement and computes `sum(S_c) / sum(N_c)` over the draw, so the statistic is the question-weighted mean
exactly as in the data. For a paired comparison the values are the per-question differences between two configurations. The 95% interval is the 2.5th to 97.5th
percentile of 10,000 draws; the two-sided p-value is `min(1, 2 * (min(#draws <= 0, #draws >= 0) + 1) / (10,000 + 1))`, which is never exactly zero. With every
question in its own cluster the procedure reproduces the question-level bootstrap (tested); with real documents the intervals are wider.

### 13.4 Multiple comparisons

Holm's step-down procedure: sort the m p-values ascending, multiply the i-th smallest (i = 0, ..., m-1) by m - i, take the running maximum, cap at 1. It controls
the chance of any false positive among the m tests and is never less powerful than Bonferroni. The **primary family** is Hybrid (convex) + rerank minus Dense + rerank
for each (encoder, reranker) pair: 10 tests per dataset, corrected within the dataset; the notebook also reports a stricter correction over both datasets (20 tests).
Secondary families (hybrid vs dense without reranker: 5; reranking effect on hybrid: 10; second reranker vs first: 5) are each corrected on their own. Subgroup tables and
RRF are descriptive only.

### 13.5 TopoGraphRAG-Bench in this repository

Unit identifier `d{doc_id}-p{page_id}-l{layout_id}`. Text layouts use their text; figure and table layouts use the vision-language-model text (default), falling back
to OCR text when it is empty (`visual_text` = `vlm`, `ocr` or `both`; chosen before any result). Units with no text are dropped; a question that needs one is excluded and
counted (3 of 2,024 with the default). Duplicate evidence references are removed. Whether a question is cross-modal or cross-page is recomputed from its gold units; disagreements with the
annotation flag are counted. There is one gold set per question (one annotation, not several annotators). Tuning pool: about a quarter of the documents, stratified by domain
(seed 13); the rest is the test set. Retrieval is within one document.

### 13.6 Threats to validity specific to this study

* The questions were generated by a language model and audited by humans on a sample, so their wording can favour lexical matching.
* TopoGraphRAG-Bench samples MMDocIR; it is not an independent corpus.
* Encoders cut text at their input limit (256 tokens for all-MiniLM-L6-v2, 512 for the others): by a word-count proxy about 11% of gold units exceed 256 tokens and 0.3% exceed 512.
* Figure and table text comes from a vision-language model; retrieval quality on them depends on that description, not on the image.
* Encoder and reranker families are not independent replicates; ten (encoder, reranker) cells per dataset are correlated through the shared questions and data.
* The speed of `bge-reranker-base` on a T4 and its loading through sentence-transformers' `CrossEncoder` are unverified; the notebook checks that it ranks a relevant passage above an irrelevant one.
