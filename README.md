# TrustRAG-Multi

**Evidence-aware multimodal retrieval-augmented generation with calibrated confidence.**

> 🚧 **Work in progress.** This repository is under active development and is pushed to incrementally. Phase 1 (multimodal evidence retrieval) is implemented and has been run on the QASPER test split with real models (results below), and a PDF demo path exists. Phases 2 (grounded generation) and 3 (trust layer) are planned. See the [checklist](#progress-checklist).

## 1. Introduction in simple terms

AI assistants that answer questions about documents can sound sure and still be wrong, and they rarely show where an
answer came from. Real documents also hold **tables, figures and scanned pages**, not just text.

TrustRAG-Multi studies how to make such a system *trustworthy*:

1. **Find the right evidence**, including tables and figures, and measure how well it was found.
2. **Tie every statement of the answer to a piece of evidence**, so a reader can check it.
3. **Estimate how much the answer can be trusted** and test whether that estimate is honest: when the system says
   "80% sure", is it right about 80% of the time? (This is called *calibration*.)
4. **Say "I don't know" when it should**, including when the documents look different from what the system was tuned on.

Most of the effort goes into measuring honestly, not into building the biggest model. The full reasoning, with all the
mathematics, is in [`DESIGN.md`](DESIGN.md).

**Overarching research question**

> Can multimodal retrieval and evidence-aware generation improve the factual reliability and verifiability of RAG
> systems for complex documents, and can the system estimate when its answers should not be trusted?

## 2. Theory in brief

Full derivations, notation and caveats are in [`DESIGN.md`, Section 5](DESIGN.md#5-theory-and-mathematics). Equations marked
*(planned)* belong to phases that are not implemented yet.

**Hybrid retrieval score.** BM25 scores are unbounded and cosine scores lie in $[-1,1]$, so scores are normalized over a
shared candidate pool before mixing. Candidate pool:

$$C_q=\text{Top-}k_{\text{dense}}(q)\cup\text{Top-}k_{\text{BM25}}(q)$$

$$\tilde S_r(u,q)=\frac{S_r(u,q)-\min_{u'\in C_q}S_r(u',q)}{\max_{u'\in C_q}S_r(u',q)-\min_{u'\in C_q}S_r(u',q)+\epsilon}$$

$$\mathrm{Score}(u,q)=\alpha\,\tilde S_{\text{dense}}(u,q)+(1-\alpha)\,\tilde S_{\text{BM25}}(u,q),\qquad\alpha\in[0,1]\ \text{tuned on a dev split}$$

**Reciprocal rank fusion (ablation).** Works on ranks, so no normalization is needed:

$$\mathrm{RRF}(u,q)=\sum_{r}\frac{1}{k_{\text{rrf}}+\mathrm{rank}_r(u,q)},\qquad k_{\text{rrf}}=60$$

**Citation recall (retrieval side, project definition)** and **citation precision**:

$$\text{Citation Recall}=\frac{|\text{Retrieved}\cap\text{Gold}_{\text{needed}}|}{|\text{Gold}_{\text{needed}}|}
\qquad
\text{Citation Precision}=\frac{|\{e\in\text{Cited}:\ e\text{ supports its claim}\}|}{|\text{Cited}|}$$

With several annotators per question, each metric is computed per annotator and the maximum is taken (QASPER convention).

**Evidence coverage** *(planned)*: the share of an answer's atomic claims supported by their cited evidence,

$$\text{Coverage} = \frac{\text{No. of supported claims}}{\text{No. of claims}}$$

**Confidence, calibration and abstention** *(planned)*:

$$\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{n}\big|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\big|,\qquad
\mathrm{Brier}=\frac1n\sum_{i=1}^{n}(\hat p_i-y_i)^2$$

$$\mathrm{Coverage}(\tau)=P(\hat c\ge\tau),\qquad\mathrm{Risk}(\tau)=P(\text{wrong}\mid\hat c\ge\tau)$$

The abstention threshold is chosen by conformal risk control (Angelopoulos et al., 2022) with loss
$L_i(\tau)=\mathbb 1[\hat c_i\ge\tau\wedge y_i=0]$:

$$
\hat{\tau} = \inf \Big\lbrace \tau : \frac{n}{n+1}\hat{R}_n(\tau) + \frac{1}{n+1} \le \alpha \Big\rbrace, \qquad \hat{R}_n(\tau) = \frac{1}{n}\sum_i L_i(\tau)
$$

This controls the joint rate $P(\text{answered}\wedge\text{wrong})$ under exchangeability. Under domain shift the guarantee
need not hold, which is what RQ6 measures (see DESIGN.md, Section 5.13).

**Paired bootstrap** over questions is used for every comparison: resample questions with replacement, report the mean
difference, a 95% percentile interval and a two-sided p-value.

## 3. Architecture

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

Stages 1–4 are implemented and run; stages 5–6 are implemented and tested offline (first Colab run pending); stages 7–10 are planned. Flagging unsupported claims is the default; removal and
regeneration are ablations.

## 4. Research questions

| RQ | Question | Comparison | Main metrics |
|---|---|---|---|
| **RQ1** | Does multimodal retrieval improve evidence recall over text-only RAG? | Text-only index vs. index with text + tables + figures | Citation recall (project definition: share of the needed gold evidence that was retrieved), broken down by evidence type |
| **RQ2** | Does hybrid retrieval improve evidence coverage compared with dense retrieval? | Dense vs. BM25 vs. normalized convex combination vs. RRF, each with and without the reranker | Citation recall (retrieval side) and evidence coverage (answer side) |
| **RQ3** | Can retrieval/evidence signals predict answer correctness? | Single signals vs. UR-RAG-style closed-form fusion vs. learned calibrator; ablation with and without evidence coverage | AUROC for correct vs. incorrect, with correctness scored against gold answers |
| **RQ4** | Does calibration improve selective answering? | Uncalibrated vs. Platt/isotonic-calibrated confidence | ECE, Brier score, reliability diagrams, risk–coverage curve / AURC |
| **RQ5** | Does abstention reduce hallucination at an acceptable coverage level? | Fixed thresholds vs. conformal risk-controlled threshold | Unsupported-claim rate and error rate at the target risk, coverage achieved |
| **RQ6** | How does performance change under distribution shift? | In-domain vs. cross-domain (e.g., calibrate on scientific, test on financial), plus shifts in evidence type and OCR quality | Change in ECE, AURC and realized risk vs. target risk under shift |

Answer correctness is always scored against gold answers, never against evidence coverage, so the confidence model does
not predict its own input. Baselines: **A** = dense retrieval over a text-only index; **B** = BM25 + dense + reranker over
a text-only index.

## Phase 1 results

First real run: QASPER *test* split (416 papers, 23,001 evidence units of which 2,878 are tables/figures, 1,451 questions,
**1,351 with gold evidence**, 253 of them needing a table or figure), real models, one run, seed 13. The dense encoder
(`intfloat/e5-small-v2`) and the fusion weight (α = 0.9) were chosen on 300 *train* papers only; the test split was touched
once. Metric: **citation recall@k**, the share of the gold evidence units found in the top *k* (best over annotators).
Intervals are 95% paired-bootstrap percentile intervals over questions (10,000 resamples for the paired tests, 5,000 for
the error bars in the figures). Tables and figures: [`results/phase1/`](results/phase1/).

### Retrieval quality (test, n = 1,351)

| Configuration | R@1 | R@5 | R@10 | Full R@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 | 0.181 | 0.503 | 0.663 | 0.594 | 0.393 | 0.423 |
| BM25 + rerank | 0.280 | 0.626 | 0.762 | 0.690 | 0.508 | 0.534 |
| Dense | 0.260 | 0.603 | 0.765 | 0.697 | 0.494 | 0.525 |
| Dense + rerank | 0.283 | 0.637 | 0.781 | 0.709 | 0.518 | 0.546 |
| Hybrid (RRF) | 0.232 | 0.583 | 0.746 | 0.673 | 0.460 | 0.496 |
| Hybrid (RRF) + rerank | 0.282 | 0.637 | 0.781 | 0.708 | 0.517 | 0.545 |
| Hybrid (convex) | 0.261 | 0.610 | 0.769 | 0.700 | 0.496 | 0.527 |
| Hybrid (convex) + rerank | 0.282 | 0.637 | 0.781 | 0.708 | 0.517 | 0.545 |

R = citation recall, MRR/nDCG as defined in [`DESIGN.md`](DESIGN.md). "TrustRAG retrieval" is the retrieval stage used in later phases: Hybrid (convex) + cross-encoder reranker over the multimodal index. Hybrid (RRF) is an ablation (a comparison variant) of the fusion step. α = 0.9 means the fused score is 90% dense score and 10% BM25 score.

![RQ2: retrieval methods](results/phase1/figures/rq2_retrieval.png)

### RQ2 — does hybrid retrieval beat dense retrieval?

| Comparison | Δ recall@5 | 95% CI | p |
|---|---|---|---|
| BM25 vs Dense | −0.101 | [−0.126, −0.075] | <0.001 |
| BM25 + rerank vs Dense | +0.023 | [+0.002, +0.044] | 0.034 |
| BM25 + rerank vs BM25 | +0.123 | [+0.102, +0.145] | <0.001 |
| Dense + rerank vs Dense | +0.034 | [+0.014, +0.054] | <0.001 |
| Hybrid (RRF) vs Dense | −0.020 | [−0.040, +0.000] | 0.054 |
| Hybrid (RRF) + rerank vs Dense | +0.034 | [+0.013, +0.054] | 0.002 |
| Hybrid (RRF) + rerank vs Hybrid (RRF) | +0.054 | [+0.034, +0.074] | <0.001 |
| Hybrid (convex) vs Dense | +0.007 | [−0.003, +0.016] | 0.183 |
| Hybrid (convex) + rerank vs Dense | +0.034 | [+0.013, +0.054] | 0.001 |
| Hybrid (convex) + rerank vs Hybrid (convex) | +0.027 | [+0.007, +0.046] | 0.006 |

*Answer for this run: No.* With the *e5-small-v2* encoder used, hybrid fusion does not improve on dense retrieval alone: the convex combination is
indistinguishable from dense (+0.007, interval contains 0), RRF is somewhat worse (−0.020, interval just touches 0), and once a cross-encoder reranker is
applied all fusion variants land at recall@5 ≈ 0.637, the same as dense + rerank. The tuning split already pointed this
way: the best α was 0.9 and α = 1.0 (pure dense) was only about 0.011 lower (recall@5 0.482 vs 0.471; no interval was
computed for this tuning difference).

![Fusion weight search](results/phase1/figures/alpha_search.png)

What the data do support: BM25 alone is clearly worse than dense (−0.101), and the reranker helps every first stage
(+0.027 to +0.123), most for BM25. After reranking the picture is tighter still: Hybrid (convex) + rerank vs. Dense + rerank is −0.0004 with an interval of
[−0.0014, +0.0002] (the two pipelines return almost the same top five, so the interval is narrow), while BM25 + rerank is
*worse* than Dense + rerank (−0.011, [−0.020, −0.003]).

### RQ1 — does multimodal retrieval beat text-only retrieval?

| Retriever | Questions | n | Δ recall@5 (multimodal − text-only) | 95% CI | p |
|---|---|---|---|---|---|
| Dense | all questions | 1351 | +0.003 | [−0.005, +0.012] | 0.462 |
| Dense | gold includes table/figure | 253 | +0.082 | [+0.050, +0.117] | <0.001 |
| Dense + rerank | all questions | 1351 | +0.005 | [−0.002, +0.012] | 0.150 |
| Dense + rerank | gold includes table/figure | 253 | +0.065 | [+0.037, +0.095] | <0.001 |
| Hybrid (convex) + rerank | all questions | 1351 | +0.007 | [−0.001, +0.014] | 0.079 |
| Hybrid (convex) + rerank | gold includes table/figure | 253 | +0.065 | [+0.037, +0.095] | <0.001 |

Across all questions the multimodal index is no better than a text-only index (+0.003 to +0.007, every interval contains
0). On the 253 questions whose gold evidence includes a table or figure it is better by 0.065–0.082 (p < 0.001).

![RQ1: multimodal index on float questions](results/phase1/figures/rq1_multimodal.png)

Recall@5 by evidence type (questions whose gold contains that type; 220 with a table, 37 with a figure):

| Index | Text | Table | Figure |
|---|---|---|---|
| Dense, text-only | 0.640 | 0.000 | 0.000 |
| Dense, multimodal | 0.625 | 0.248 | 0.108 |
| Dense + rerank, text-only | 0.674 | 0.000 | 0.000 |
| Dense + rerank, multimodal | 0.664 | 0.189 | 0.108 |

**How to read this.** The RQ1 gap on float questions is partly true by construction: QASPER provides floats only as
captions, and a text-only index contains no floats, so its recall on them is 0 by definition. The informative findings
are the others: (a) the gain does not show up over all questions, because only 253 of 1,351 questions need a float, and
(b) the multimodal index loses a little on text evidence (text recall 0.640 → 0.625 for dense, 0.674 → 0.664 with
reranking; point estimates, no interval computed), because float units compete with text for the top five. The figure
recall (0.108, n = 37) is based on very few questions and is noisy. Table recall drops from 0.248 to 0.189 after reranking
(point estimates only); one possible reason is that linearized tables look unlike the passages the reranker was trained on,
but this was not tested.

### Baselines

| Comparison | Δ recall@5 | 95% CI | p |
|---|---|---|---|
| TrustRAG vs baseline A | +0.037 | [+0.016, +0.057] | 0.001 |
| TrustRAG vs baseline B | +0.007 | [−0.001, +0.014] | 0.079 |
| baseline B vs baseline A | +0.030 | [+0.010, +0.050] | 0.003 |

Baseline A = dense, text-only; baseline B = hybrid + reranker, text-only; TrustRAG = hybrid + reranker over the multimodal
index. Most of the gain over A comes from the reranker (B vs. A, +0.030). The multimodal index adds +0.007 on top of B,
which is not significant on its own (p = 0.079).

Dense encoder selection (recall@5):

| Encoder | Tuning (train, 300 papers) R@5 | Test R@5 |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | 0.447 | 0.593 |
| `intfloat/e5-small-v2` | 0.471 | 0.603 |
| `sentence-transformers/all-MiniLM-L6-v2` | 0.375 | 0.537 |

### Caveats

- **One run, one seed**, small encoders (`e5-small-v2`, `bge-small`, `MiniLM`) and one reranker
  (`cross-encoder/ms-marco-MiniLM-L6-v2`). A larger or a weaker encoder could change the RQ2 conclusion; this run does not
  say how hybrid fusion behaves with other encoders.
- **Bootstrap over questions** treats questions as independent, but questions from the same paper are correlated, so the
  intervals are probably somewhat too narrow. No correction for the number of comparisons was applied; the p-values near
  0.03–0.08 should be read with that in mind.
- **Section headings.** QASPER annotators sometimes cite a section heading as evidence. Headings are not indexed by
  default (they are not content). This changes which gold units a question has, so recall is not comparable to numbers
  computed with headings as units. For BM25 on the test split, indexing headings *lowered* recall@5 by 0.030
  ([−0.040, −0.021]); the same check for the dense retrievers was not run (`INCLUDE_HEADINGS` in the notebook does it).
- **Captions only.** Tables and figures enter the index as their captions (QASPER provides no table or figure content),
  which is why Phase 2 adds table-body and figure-description evidence.
- **MRR** is computed from the saved top-20 rankings; for the two re-scored questions with no gold unit in the top 20 it
  is bounded rather than exact, an effect of less than 1e-4 on the mean.
- Absolute recall values are specific to this evidence definition and should not be compared with numbers reported for
  other QASPER evidence metrics without checking the definition.
- Model versions are not pinned (see *Reproducibility notes*).

## Robustness study: more encoders, more rerankers, a second dataset

*Status: run on Colab (T4) on 21 Dec 2026, one run, seed 13. Tables: [`results/robustness/`](results/robustness/); figures:
[`results/robustness/figures/`](results/robustness/figures/). Numbers below are read from those tables.*

**Why.** Phase 1 used one encoder, one reranker, one tuning sample, and a dataset in which tables and figures are only
captions. Hybrid retrieval tied dense retrieval there. This study asks whether that tie holds across encoders and rerankers and on
a dataset whose tables and figures carry content.

**Second dataset: TopoGraphRAG-Bench** (*TopoGraphRAG-Bench: Evaluating Multimodal GraphRAG on Layout-Grounded Evidence Reasoning*, arXiv:2610.09360).
2,024 questions over 201 long documents taken from MMDocIR (*MMDocIR: Benchmarking Multimodal Retrieval for Long Documents*, arXiv:2501.08828).
A question's gold evidence is a list of layout units (paragraph, figure or table) of one document. Checked on the real files: all 4,628
evidence references resolve to a unit, with no page or type mismatch. In this repo's loader (`vlm` text for figures and tables):

| Item | Value |
|---|---|
| Documents / retrievable units | 201 / 64,969 (58,531 text, 4,586 figure, 1,852 table); 2,382 units without any text are dropped |
| Questions used | 2,021 (3 excluded because a needed unit has no text): 302 single-hop, 1,011 bridge-chain, 708 synthesis |
| Gold units per question | 2.29 on average, at most 6 |
| Questions needing a figure or table | 1,350 |
| Tuning / test split | 51 / 150 documents (stratified by domain, seed 13); 1,530 test questions |
| Gold units above ~256 tokens (word-count proxy) | 11.0%; above ~512 tokens: 0.3% |

BM25 alone, within one document, on the 1,530 test questions: recall@5 = 0.602 (95% CI over documents 0.569–0.634). This is a check
that the data and loader work, not a study result, and it is not comparable with the QASPER numbers (different evidence definition).

**Protocol (fixed before any result).** Five encoders (`e5-small-v2`, `bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `bge-base-en-v1.5`, `e5-base-v2`), two
rerankers (`ms-marco-MiniLM-L6-v2`, `bge-reranker-base`), both datasets. α is tuned per encoder on documents disjoint from the test set, on 5 subsamples
(QASPER: 300 of the 888 training papers each; TopoGraphRAG-Bench: 30 of the 51 tuning documents each); the median is used on the test set and the
test result under each other chosen α is reported. Intervals and tests resample **documents**, not questions. The one **primary comparison** is
Hybrid (convex) + rerank vs Dense + rerank, for each encoder × reranker pair (10 per dataset), Holm-corrected; the secondary families (hybrid vs dense
without reranker, effect of reranking, second vs first reranker) are corrected separately, and everything else is descriptive. Details are in
[`DESIGN.md`](DESIGN.md#13-robustness-study).

**Results (citation recall@5, test split; intervals resample documents).**

*Primary comparison: Hybrid (convex) + rerank minus Dense + rerank* (positive = hybrid better; `p_Holm` corrects the 10 comparisons of a dataset):

| Encoder | Reranker | QASPER (414 test papers) | TopoGraphRAG-Bench (150 test documents) |
|---|---|---|---|
| e5-small-v2 | ms-marco-MiniLM-L6-v2 | -0.000 [-0.001, +0.000], p_Holm = 1.000 | +0.010 [+0.004, +0.017], p_Holm = 0.005 |
| e5-small-v2 | bge-reranker-base | -0.003 [-0.006, +0.001], p_Holm = 1.000 | +0.012 [+0.005, +0.020], p_Holm = 0.005 |
| bge-small-en-v1.5 | ms-marco-MiniLM-L6-v2 | +0.000 [-0.006, +0.007], p_Holm = 1.000 | +0.008 [-0.000, +0.016], p_Holm = 0.107 |
| bge-small-en-v1.5 | bge-reranker-base | -0.003 [-0.009, +0.004], p_Holm = 1.000 | +0.013 [+0.004, +0.022], p_Holm = 0.012 |
| all-MiniLM-L6-v2 | ms-marco-MiniLM-L6-v2 | +0.006 [-0.001, +0.013], p_Holm = 0.686 | +0.024 [+0.015, +0.033], p_Holm = 0.002 |
| all-MiniLM-L6-v2 | bge-reranker-base | -0.001 [-0.009, +0.006], p_Holm = 1.000 | +0.027 [+0.018, +0.036], p_Holm = 0.002 |
| bge-base-en-v1.5 | ms-marco-MiniLM-L6-v2 | -0.003 [-0.007, +0.001], p_Holm = 1.000 | +0.008 [+0.002, +0.015], p_Holm = 0.022 |
| bge-base-en-v1.5 | bge-reranker-base | -0.004 [-0.009, +0.000], p_Holm = 0.686 | +0.017 [+0.010, +0.025], p_Holm = 0.002 |
| e5-base-v2 | ms-marco-MiniLM-L6-v2 | +0.004 [+0.000, +0.008], p_Holm = 0.380 | +0.006 [-0.001, +0.014], p_Holm = 0.107 |
| e5-base-v2 | bge-reranker-base | +0.003 [-0.002, +0.008], p_Holm = 1.000 | +0.012 [+0.005, +0.019], p_Holm = 0.004 |

* **QASPER: no difference.** All ten differences lie between −0.004 and +0.006, and none is significant (smallest `p_Holm` = 0.38). This confirms the Phase 1 tie
  for four more encoders and a second reranker.
* **TopoGraphRAG-Bench: a small, consistent advantage for the hybrid.** All ten differences are positive (+0.006 to +0.027); 8 of 10 stay significant after Holm within the
  dataset and 7 of 10 when all 20 comparisons of both datasets are corrected together (the three that fail are the `ms-marco` pairs of bge-small, bge-base and e5-base; bge-small + `ms-marco` and
  e5-base + `ms-marco` also fail within the dataset). The effect is about one recall point, not a large gain.
* **Without a reranker the picture differs.** On TopoGraphRAG-Bench the hybrid beats dense by +0.07 to +0.13 for every encoder (all `p_Holm` = 0.001), and dense alone is *below* BM25 (0.47–0.55 against 0.602). On QASPER dense beats BM25
  (0.54–0.62 against 0.502) and the hybrid adds +0.006 to +0.022 for four encoders (only bge-base-en-v1.5 is significant after Holm, +0.017, `p_Holm` = 0.007; all-MiniLM-L6-v2 has `p_Holm` = 0.08) and −0.001 for e5-base-v2.
  The reranker removes most of the first-stage gap on TopoGraphRAG-Bench, which is why the primary differences are small.
* **Rerankers behave differently on the two datasets.** On QASPER `ms-marco-MiniLM-L6-v2` improves the hybrid by +0.019 to +0.076 (four of five encoders significant), while `bge-reranker-base` *lowers* recall@5 by 0.053 to 0.102
  (all five significant), to about 0.51 whatever the first stage. On TopoGraphRAG-Bench `bge-reranker-base` is better than `ms-marco` for every encoder (+0.029 to +0.031, all `p_Holm` = 0.004), and reranking the hybrid is mostly
  not distinguishable from no reranking (only all-MiniLM-L6-v2 + `bge-reranker-base` gains, +0.041; e5-base-v2 + `ms-marco` loses 0.025). **Why this happens is tested in the next subsection.**
* **Best configurations** are close to each other. QASPER: 0.628–0.640 for the five encoders with `ms-marco` (dense or hybrid; the intervals overlap). TopoGraphRAG-Bench: up to 0.642 (bge-base hybrid + `bge-reranker-base`), and BM25 + `bge-reranker-base` reaches 0.639,
  so a strong reranker on top of BM25 is already as good as any combination here.
* **RRF** (descriptive, not tested) is below convex fusion without a reranker (QASPER −0.011 to −0.037; TopoGraphRAG-Bench −0.009 to −0.034) and within about 0.005 of it with a reranker.
* **Fusion weight α** differs by dataset. QASPER favours the dense side (median α 0.7–0.9; samples differ by up to 0.2 for bge-base and e5-base), TopoGraphRAG-Bench is close to balanced (0.4–0.5, samples differ by up to 0.2). The test recall under the other α values
  that samples chose differs by at most 0.014 (e5-base-v2 on QASPER; 0.011 for all-MiniLM-L6-v2 on TopoGraphRAG-Bench), so the exact choice of α matters little at this grid resolution.
* **Questions that need a figure or table** (exploratory, no correction): on TopoGraphRAG-Bench (1,014 test questions) the ordering is the same as overall (e5-small-v2: dense 0.462, hybrid 0.576, hybrid + `bge-reranker-base` 0.597). On QASPER (253 questions, captions only) the hybrid is
  not better than dense (e5-small-v2 0.530 vs 0.530; all-MiniLM-L6-v2 0.568 vs 0.591).

**Why `bge-reranker-base` lowers recall on QASPER.** We tested this on a sample, with the script `scripts/diagnose_reranker.py`
(outputs in [`results/robustness/bge_diagnosis/`](results/robustness/bge_diagnosis/): `summary.json`, `per_question.csv`, `failures.md`, cached `scores.json`).
Setting: 150 random QASPER test questions with gold evidence, BM25 inside the paper, the top 30 candidates reranked by `ms-marco-MiniLM-L6-v2` and by `bge-reranker-base`, citation recall@5.

| Test | Result |
|---|---|
| Recall@5: BM25 alone / + ms-marco / + bge | 0.476 / 0.587 / 0.383, so bge is worse than no reranking; bge is worse than ms-marco on 45 questions and better on 6 |
| Ties, truncation, length, missing gold | Ruled out: 1 question has a duplicate bge score; 0.5% of pairs exceed 512 tokens for bge; gold and candidate paragraphs are both about 82 words; the gold is among the 30 candidates for 92% of questions |
| Abstract bias | Not the cause: removing all abstract paragraphs lifts bge only from 0.383 to 0.403 (ms-marco 0.587 to 0.604); bge puts an abstract first for 28 questions, ms-marco for 19 |
| Agreement with BM25 order (Spearman) | ms-marco 0.65, bge 0.36 |
| Mix reranker rank with BM25 rank (weight on the reranker 1 / 0.75 / 0.5 / 0.25 / 0) | ms-marco 0.587 / 0.558 / 0.522 / 0.511 / 0.476; bge 0.383 / 0.441 / 0.452 / 0.481 / 0.476 |

Reading: `ms-marco-MiniLM-L6-v2` keeps the lexical signal of the question, so its ranking stays close to BM25 and adds to it. `bge-reranker-base` rewards topical
similarity instead, so it often ranks a generic background paragraph first with high confidence: for "What blackmarket services do they look at?" it puts an introduction
sentence about Twitter first (score 0.91) and the paragraph that names the two blackmarket sites scores 0.003 (more cases in `failures.md`). Mixing its ranks with BM25 never beats BM25 alone
(best 0.481 against 0.476), so on QASPER it adds no useful signal. QASPER evidence is the paragraph that states the answer in the question's own words, which is what the first model prefers.
**Limits:** one sample of 150 questions with BM25 candidates, not the full test set or the encoder-based candidates of the main grid; the reading fits every test above, but no experiment
isolates the cause (that would need a model differing from bge only in its training data).

**What this does and does not show.** It shows that the Phase 1 tie is not an artefact of one encoder or reranker on QASPER, and that on a dataset where figures and tables carry text the hybrid is better than dense, by a lot without a reranker and slightly with one.
It does not show *why*. One reading is that dense encoders match figure and table descriptions less well than keywords do, but no experiment here tests that; the LLM-generated questions of TopoGraphRAG-Bench may also favour keyword overlap, and the two datasets differ in many other ways.
The documents of TopoGraphRAG-Bench come from MMDocIR, the grid shares questions across its cells, and there is one run with one seed, so these are not independent replications.

**Run notes.** The Google Drive used for the run reported 0 MB free space at the TopoGraphRAG-Bench download, and the exported run folder contained empty files. The tables, figures and notebook outputs agree with each other and with the saved manifest, but caches on Drive may be incomplete, so a rerun may recompute them.
The QASPER test split has 414 papers with at least one question with gold evidence (Phase 1 counted 416 papers in total).

**Known limits.** TopoGraphRAG-Bench questions were generated by a language model (humans audited 15%), so wording may favour lexical matching; its documents come
from MMDocIR, so it is not an independent source; the new annotations are for academic, non-commercial research, and MMDocIR's own terms apply to the documents;
the tuning samples overlap heavily because the tuning pool is small; `bge-reranker-base` loads through sentence-transformers and ranks a trivial pair correctly, but its behaviour on QASPER is unexplained (see above).

**Run it:** `notebooks/03_robustness.ipynb` (Colab, T4). `python scripts/audit_topographrag.py` repeats the data audit without any model; `python scripts/diagnose_reranker.py` repeats the reranker diagnosis (`--analyse-only` reuses the cached scores).

### Phase 2, Delivery 2a — evidence selection and grounded generation (stages 5–6)

*Status: code and tests written; **not yet run on real models**. Nothing below is a result.*

**Stage 5, evidence selection** (`trustrag.grounding.evidence`). From the reranked list it builds a bounded evidence set E: exact and near duplicates removed (token-set overlap ≥ 0.9, the better-ranked copy is kept),
at most 8 units and 1,200 words, a unit longer than 200 words cut and marked. Every unit gets a short tag `E1 … En`; a table or figure also gets the last 60 words of the text unit that precedes it in the document
as context (a heuristic: we do not know where a float is referenced). **Stage 6, grounded generation** (`trustrag.grounding.generation`). A chat model reads only E and replies with JSON: an answer, a list of claims each citing tags, and a flag
`enough_evidence`. Every cited tag that is not in E is rejected and counted; a claim without a citation is kept and flagged (it will count as unsupported in stage 8). Decoding is greedy; the prompt is versioned (`gen-v1`).
The generators are Qwen2.5 Instruct models in 4-bit (bitsandbytes, Colab GPU). The 4-bit loading path could not be tested without a GPU; the model-loading and generation code was tested with `Qwen/Qwen2.5-0.5B-Instruct` on CPU.

**Notebook** `notebooks/04_phase2a_grounded_generation.ipynb`: three systems on the same 200 test questions per dataset (QASPER, TopoGraphRAG-Bench) — A (dense, text index), B (hybrid + `ms-marco-MiniLM-L6-v2`, text index), TrustRAG-Multi (hybrid + reranker, text + table + figure index) — each with two encoders and three generator sizes.
Encoders: `bge-base-en-v1.5` and `bge-small-en-v1.5`, the top two of the robustness study by recall@5 of hybrid + `ms-marco-MiniLM-L6-v2` averaged over both datasets (0.6246 and 0.6238; the five encoders are within 0.004 of each other and their intervals overlap, so this is a defensible choice, not evidence that these two are better than the rest), each with its own tuned α from that study.
Generators: `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct` and `Qwen2.5-14B-Instruct`, all in 4-bit so that size is the only change (7,200 generations in total). All outputs go under one folder (`DRIVE_OUTPUT_DIR`); every 8 answers are checkpointed, a GPU out-of-memory error is handled by halving the batch and, if needed, releasing and reloading the model, and a restart continues from the last checkpoint (`LazyHFChatLLM`, `run_generation_resilient`). Speed and the 14B model's fit on a 16 GB GPU have not been measured.
It reports what needs no verifier: reply parse rates, uncited-claim and rejected-tag rates, how much of the gold evidence is in E (`gold_in_E`, split by unit type: the content-level view of RQ1), the share of cited units that are gold, and a token-F1 sanity check of the answer. It does **not** report support or coverage; those need stage 7 (Delivery 2b).
Naming note: `gold_in_E` is retrieval-side citation recall as defined in this project. The grounding literature (ALCE, Gao et al., arXiv 2305.14627) uses "citation recall" and "citation precision" for claim-level support measured by an entailment model, which is a different quantity; the Phase 2 metrics will be called *evidence coverage* and *citation precision* with the definitions given in DESIGN.md, section 6.

## Demo: your own PDFs

Phase 1 ends with a working path from a PDF to ranked evidence. Retrieval only: no generated answer yet (Phase 2) and no
confidence estimate (Phase 3). Each result gives the document, page, evidence type (text / table / figure), the unit id
that Phase 2 will cite, and a **cropped image of the exact region in the PDF** (outlined in red), so every hit can be
checked by eye.

```bash
# BM25 only: no model download
python -m trustrag.demo paper.pdf -q "What is the error after scaling?" --mode bm25 --crop-dir crops/
# the evaluated pipeline: e5-small-v2 + BM25 (alpha 0.9) + cross-encoder reranker (downloads two small models once)
python -m trustrag.demo paper.pdf other.pdf -q "Which factory is hardest?" --types text,table -k 3
```

In Colab use `notebooks/02_demo_user_documents.ipynb` (upload PDFs, ask questions, see the crops). Without an upload it
runs on a built-in synthetic two-column paper. The `full` mode uses the models and fusion weight selected in Phase 1 on QASPER;
this says nothing about how well *your* PDFs are parsed.

**Checked on:** a synthetic two-column PDF and a LaTeX two-column paper (booktabs table, raster and vector figure).
That check found and fixed three parser defects: rows of tables with horizontal rules only were merged into one row,
tick labels of vector charts entered the index as text, and words hyphenated at a line end stayed split. **Not checked:**
`full` mode with real models on user PDFs, scanned documents (rejected: they need OCR), PDFs from other producers (Word,
InDesign, scanners with OCR layers), and non-English documents.

**Known limits.** Only raster images become figure units, and only their captions are searched; vector charts are not
detected (their caption is still found as text). Tables rely on ruling lines or text alignment and can come out wrong
for unusual layouts, so look at the crop. A paragraph continuing in the next column or page is two units. Reading order
follows the PDF's content stream, which is column by column for LaTeX but not guaranteed for every producer.

## Progress checklist

**Legend:** checked = done. "Offline" means unit-tested and smoke-tested on synthetic data, but not yet run on real data (applies to the demo path only; Phase 1 and the robustness study have real-data runs).

**Phase 1 — Multimodal evidence retrieval** (stages 1–4; RQ1 at caption level, RQ2 retrieval side)

- [x] Project scaffold, packaging, requirements, `.gitignore`
- [x] Core schema (`EvidenceUnit`, `QAExample`) and `DocumentStore` with stable evidence IDs
- [x] Atomic file IO, resumable checkpoints, seeding
- [x] QASPER loader (HuggingFace Parquet branch or raw JSON) with gold-evidence mapping and mapping-rate check
- [x] PDF parser (text blocks, tables linearized row by row, raster figures with captions; checked on a real two-column LaTeX PDF, see [Demo](#demo-your-own-pdfs))
- [x] BM25 (own implementation, checked against a reference implementation)
- [x] Dense retrieval with model-specific prefixes and sharded, resumable embedding cache
- [x] Hybrid fusion: normalized convex combination and RRF
- [x] Cross-encoder reranker with persistent score cache
- [x] Retrieval metrics (citation recall, full recall, hit, MRR, nDCG, per-type recall)
- [x] Paired bootstrap, resumable experiment runner, α tuning with tie-break
- [x] Result plots with 95% confidence intervals
- [x] Phase 1 notebook (Colab-ready) with smoke-test mode
- [x] Offline test suite (47 tests) and offline notebook execution
- [x] README, `DESIGN.md`, LICENSE
- [x] Run the Phase 1 notebook on Colab with real QASPER and real models
- [x] Check the QASPER evidence-mapping rate on real data and fix the loader (96% mapped → 100% of non-heading strings; section headings handled explicitly, see [`DESIGN.md`](DESIGN.md#7-data-and-experimental-protocol))
- [x] Record Phase 1 results in this README (see [Phase 1 results](#phase-1-results))
- [x] Wire the PDF parser into a demo path for user-supplied documents (`trustrag.demo`, `notebooks/02_demo_user_documents.ipynb`)

**Robustness study** (second dataset, encoder and reranker grid) — *done: run on Colab, results in the README section above*

- [x] TopoGraphRAG-Bench loader (pinned revision, gold ids resolve to units, empty units and excluded questions counted) and data audit
- [x] Document-level (cluster) paired bootstrap and Holm correction
- [x] Multi-encoder, multi-reranker grid with per-encoder α, repeated tuning samples and α sensitivity
- [x] `notebooks/03_robustness.ipynb` executed end to end in smoke mode
- [x] Run `notebooks/03_robustness.ipynb` on Colab with real models and record the results here
- [x] Diagnose why `bge-reranker-base` lowers recall on QASPER (`scripts/diagnose_reranker.py`; Result: not a bug; it rewards topical background over the answer-bearing paragraph, see the robustness results)

**Phase 2 — Evidence grounding** (stages 5–8; RQ1 content, RQ2 coverage) — *in progress: Delivery 2a (stages 5–6) written, not yet run on real models; 2b (stage 7) and 2c (stage 8, baselines end to end, results) planned*

- [x] Evidence selection (stage 5): dedupe, bounded set with tags E1…En, context for tables and figures (`trustrag.grounding.evidence`; tested offline)
- [ ] Table-body and figure-description evidence
- [x] Grounded generation (stage 6) with a pluggable LLM; cited tags outside the set are rejected (`trustrag.grounding`; tested offline and with a small real model on CPU)
- [ ] Run `notebooks/04_phase2a_grounded_generation.ipynb` on Colab (Qwen2.5-7B-Instruct, 4-bit) and record the results here
- [ ] Claim splitting and NLI-style verification, LLM judge as second verifier
- [ ] Hand-label ~150–200 claim–evidence pairs and report verifier agreement
- [ ] Grounding resolution and per-claim records (evidence coverage, citation precision)
- [ ] Financial domain (FinQA / TAT-QA)
- [ ] Baselines A/B end to end (answers, not only retrieval)

**Phase 3 — Trust layer** (stages 9–10; RQ3–RQ6) — *planned*

- [ ] Confidence features and estimators (single signals, UR-RAG-style fusion, learned calibrator)
- [ ] Feature ablation with and without evidence coverage
- [ ] Platt / isotonic calibration; ECE, Brier, reliability diagrams
- [ ] Risk–coverage curves and AURC
- [ ] Conformal risk-controlled abstention vs. fixed thresholds
- [ ] Distribution-shift experiments (scientific → financial, evidence type, OCR quality)
- [ ] Hand-built Level 4–5 stress set
- [ ] Systematic literature check on the novelty of RQ6 before any paper claim
- [ ] Minimal Streamlit demo

## Project structure

```
TrustRAG-Multi/
├── README.md                          # entry point (this file)
├── DESIGN.md                          # single source: idea, RQs, architecture, mathematics, protocol
├── LICENSE                            # MIT
├── pyproject.toml
├── requirements.txt
├── notebooks/
│   ├── 01_phase1_retrieval.ipynb      # main entry point for Phase 1 (Colab)
│   ├── 02_demo_user_documents.ipynb   # demo: ask questions about your own PDFs (Colab)
│   ├── 03_robustness.ipynb            # encoder x reranker grid on QASPER and TopoGraphRAG-Bench (Colab)
│   └── 04_phase2a_grounded_generation.ipynb  # stages 5-6: evidence sets and cited claims, systems A / B / TrustRAG-Multi (Colab)
├── src/trustrag/
│   ├── schema.py                      # EvidenceUnit, QAExample
│   ├── store.py                       # DocumentStore
│   ├── utils.py                       # atomic IO, checkpoints, seeding
│   ├── offline.py                     # offline stand-in models + synthetic data and PDF (smoke tests)
│   ├── demo.py                        # PDFs -> index -> ranked, citable evidence (CLI: python -m trustrag.demo)
│   ├── ingestion/                     # qasper.py, topographrag.py, pdf_parser.py
│   ├── retrieval/                     # bm25.py, dense.py, fusion.py, reranker.py, pipeline.py
│   ├── grounding/                     # evidence.py (stage 5), generation.py + llm.py (stage 6), summary.py
│   └── evaluation/                    # retrieval_metrics.py, runner.py, stats.py, robustness.py, plots.py
├── scripts/
│   ├── audit_qasper_mapping.py        # evidence-mapping accounting + heading sensitivity (BM25)
│   ├── audit_topographrag.py          # TopoGraphRAG-Bench data audit + BM25 sanity check
│   ├── diagnose_reranker.py           # why bge-reranker-base lowers recall on QASPER (scoring + one-factor tests)
│   └── rescore_phase1.py              # re-score a finished run under the current loader; rebuilds tables and figures
├── results/robustness/                # data audit (and, after the Colab run, the study tables)
├── results/phase1/                    # Phase 1 tables (CSV), figures (PNG), rescoring report
├── tests/                             # offline pytest suite (no downloads)
└── data/                              # raw / processed / benchmark (git-ignored contents)
```

Later phases will add `generation/`, `grounding/` and `confidence/` packages and further notebooks.

## How to run and reproduce

**Google Colab (recommended; needs a GPU runtime, e.g. T4)**

1. Open `notebooks/01_phase1_retrieval.ipynb` in Colab (*File → Open notebook → GitHub*).
2. In the first cell set `REPO_URL` to this repository's URL.
3. Optional first check: set `SMOKE_TEST = True` and run all cells. It uses synthetic data and offline stand-in models and
   finishes in seconds; its numbers mean nothing.
4. Set `SMOKE_TEST = False` and run all cells. The notebook clones the repo, installs `requirements.txt`, mounts Google
   Drive and writes to `MyDrive/trustrag_runs/phase1/` (`results/` for CSV, `figures/` for PNG).

**If the runtime disconnects, run all cells again.** Embeddings (sharded), reranker scores, finished configurations,
finished questions within a configuration and the α search are loaded from checkpoints instead of recomputed. Writes are
atomic, so a disconnect mid-write cannot corrupt a checkpoint.

**What the notebook does.** It selects the dense encoder and α on 300 papers of the QASPER *train* split, then evaluates all
configurations once on the *test* split, and reports paired-bootstrap comparisons for RQ1 and RQ2. The *validation* split
is kept for Phase 3 calibration. Seed: 13.

**Local setup and tests**

```bash
git clone https://github.com/baksho/TrustRAG-Multi
cd TrustRAG-Multi
pip install -r requirements.txt
pytest -q          # offline, no downloads; 94 tests
```

**Reproducibility notes.** The seed, split sizes and model IDs are set in the first notebook cell. Model weights are
downloaded from the HuggingFace Hub and are not version-pinned yet, so results may change if a model repository is updated.
The Phase 1 numbers above come from one Colab run; the committed notebook has no outputs, so the saved run outputs are not in the repository (only the summary tables and figures under `results/phase1/`).

## References

Verified against OpenAlex (title, authors, year, DOI or arXiv ID). The complete list, with all 22 entries, is in
[`DESIGN.md`, Section 12](DESIGN.md#12-references).

* Dasigi et al. (2021). *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* (QASPER). NAACL. DOI 10.18653/v1/2021.naacl-main.365
* *TopoGraphRAG-Bench: Evaluating Multimodal GraphRAG on Layout-Grounded Evidence Reasoning.* arXiv:2610.09360 (second dataset; authors not recorded here, to be added from the paper)
* *MMDocIR: Benchmarking Multimodal Retrieval for Long Documents.* arXiv:2501.08828 (source documents of TopoGraphRAG-Bench; authors to be added from the paper)
* Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* DOI 10.1561/1500000019
* Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR. DOI 10.1145/1571941.1572114
* Gao et al. (2023). *Enabling Large Language Models to Generate Text with Citations* (ALCE). EMNLP. DOI 10.18653/v1/2023.emnlp-main.398
* Min et al. (2023). *FActScore.* EMNLP. DOI 10.18653/v1/2023.emnlp-main.741
* Zha et al. (2023). *AlignScore.* ACL. DOI 10.18653/v1/2023.acl-long.634
* Guo et al. (2017). *On Calibration of Modern Neural Networks.* ICML. arXiv:1706.04599
* Geifman & El-Yaniv (2017). *Selective Classification for Deep Neural Networks.* NeurIPS. arXiv:1705.08500
* Angelopoulos et al. (2022). *Conformal Risk Control.* ICLR 2024. arXiv:2208.02814
* Chen et al. (2025). *SGIC: A Self-Guided Iterative Calibration Framework for RAG.* ACL. DOI 10.18653/v1/2025.acl-long.1376
* Yeh et al. (2026). *Retrieval-Augmented Linguistic Calibration.* arXiv:2605.19344
* Kang et al. (2024). *C-RAG: Certified Generation Risks for Retrieval-Augmented Language Models.* ICML. arXiv:2402.03181
* Mittal, Farag & Lu (2026). *UR-RAG: Unified Risk Calibration for Retrieval-Augmented Generation.* Research Square preprint, not peer reviewed. DOI 10.21203/rs.3.rs-9985651/v1

## License

MIT, see [`LICENSE`](LICENSE). QASPER and the models used carry their own licenses. TopoGraphRAG-Bench's new annotations are released for academic,
non-commercial research and its documents follow MMDocIR's terms; the data is downloaded at run time and not redistributed here.
