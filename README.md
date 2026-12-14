# TrustRAG-Multi

**Evidence-aware multimodal retrieval-augmented generation with calibrated confidence.**

> 🚧 **Work in progress.** This repository is under active development and is pushed to incrementally. Phase 1
> (multimodal evidence retrieval) is implemented and tested offline; now it is to be run on the real dataset. Phases 2 and 3 are planned. See the [checklist](#progress-checklist).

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

Stages 1–4 are implemented; stages 5–10 are planned. Flagging unsupported claims is the default; removal and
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

## Progress checklist

**Legend:** checked = done. "Offline" means unit-tested and smoke-tested on synthetic data, but not yet run on real data.

**Phase 1 — Multimodal evidence retrieval** (stages 1–4; RQ1 at caption level, RQ2 retrieval side)

- [x] Project scaffold, packaging, requirements, `.gitignore`
- [x] Core schema (`EvidenceUnit`, `QAExample`) and `DocumentStore` with stable evidence IDs
- [x] Atomic file IO, resumable checkpoints, seeding
- [x] QASPER loader (HuggingFace Parquet branch or raw JSON) with gold-evidence mapping and mapping-rate check
- [x] PDF parser (text blocks, tables linearized row by row, raster figures with captions)
- [x] BM25 (own implementation, checked against a reference implementation)
- [x] Dense retrieval with model-specific prefixes and sharded, resumable embedding cache
- [x] Hybrid fusion: normalized convex combination and RRF
- [x] Cross-encoder reranker with persistent score cache
- [x] Retrieval metrics (citation recall, full recall, hit, MRR, nDCG, per-type recall)
- [x] Paired bootstrap, resumable experiment runner, α tuning with tie-break
- [x] Result plots with 95% confidence intervals
- [x] Phase 1 notebook (Colab-ready) with smoke-test mode
- [x] Offline test suite (23 tests) and offline notebook execution
- [x] README, `DESIGN.md`, LICENSE
- [ ] **Run the Phase 1 notebook on Colab with real QASPER and real models**
- [ ] Check the QASPER evidence-mapping rate on real data and fix the loader if needed
- [ ] Record Phase 1 results in this README
- [ ] Wire the PDF parser into a demo path for user-supplied documents

**Phase 2 — Evidence grounding** (stages 5–8; RQ1 content, RQ2 coverage) — *planned*

- [ ] Evidence selection (dedupe, keep float + caption + context, bounded evidence set)
- [ ] Table-body and figure-description evidence
- [ ] Grounded generation with a pluggable LLM (claims must cite evidence IDs from the set)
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
│   └── 01_phase1_retrieval.ipynb      # main entry point for Phase 1 (Colab)
├── src/trustrag/
│   ├── schema.py                      # EvidenceUnit, QAExample
│   ├── store.py                       # DocumentStore
│   ├── utils.py                       # atomic IO, checkpoints, seeding
│   ├── offline.py                     # offline stand-in models + synthetic data (smoke tests)
│   ├── ingestion/                     # qasper.py, pdf_parser.py
│   ├── retrieval/                     # bm25.py, dense.py, fusion.py, reranker.py, pipeline.py
│   └── evaluation/                    # retrieval_metrics.py, runner.py, plots.py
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
pytest -q          # offline, no downloads; 23 tests
```

**Reproducibility notes.** The seed, split sizes and model IDs are set in the first notebook cell. Model weights are
downloaded from the HuggingFace Hub and are not version-pinned yet, so results may change if a model repository is updated.
Real-data numbers have not been produced yet.

## References

Verified against OpenAlex (title, authors, year, DOI or arXiv ID). The complete list, with all 22 entries, is in
[`DESIGN.md`, Section 12](DESIGN.md#12-references).

* Dasigi et al. (2021). *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* (QASPER). NAACL. DOI 10.18653/v1/2021.naacl-main.365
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

MIT, see [`LICENSE`](LICENSE). QASPER and the models used carry their own licenses.
