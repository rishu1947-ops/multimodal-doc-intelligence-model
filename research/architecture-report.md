# Multimodal Financial Document Intelligence: Research & Recommended Architecture

**Date:** 2 December 2026
**Scope:** A system that reads financial documents (10-Ks, 10-Qs, annual reports, broker research, investor decks) and answers questions over their **text, tables, and charts/graphs**, with the main focus on charts.

---

## 1. Executive Summary

**Recommendation:** Don't train one end-to-end model from scratch. Build a **hybrid, agentic pipeline** around a small number of open-weight vision-language models (VLMs). Each VLM gets fine-tuning only where the research shows it pays off:

1. **Parse** every page into structured elements (text blocks, tables, charts) with a layout-aware document parser.
2. **Convert charts into data**: turn each chart into a structured table plus metadata (axes, legend, units, period). This step is called chart derendering. Keep the cropped image as evidence.
3. **Index two ways**: text/table embeddings plus page-image embeddings (ColQwen-style late interaction), with financial metadata attached.
4. **Reason with tools**: a VLM planner/reasoner gets **cropped** evidence images and the extracted tables, and does all arithmetic in a Python/SQL tool.
5. **Verify and audit**: an independent verifier pass gives a confidence signal, every answer carries an evidence trail, and low-confidence answers go to a human reviewer.

**Why this design.** The 2025–2026 literature points the same way on four points:

- Even frontier models score **below 65/100** on document-level financial multimodal reasoning, against **79** for human experts. Their weakest areas are **numerical estimation from charts** and **cross-page grounding** (FinDocMRE, 2026).
- **Cropping** the relevant chart helps a lot compared with feeding whole PDF pages. Drawing bounding boxes on the page can actually *hurt* (FinDocMRE ablation).
- Splitting chart QA into **plan → OCR → legend grounding → inspect → verify** steps gains +5 to +8 points over zero-shot, on both proprietary and open-weight backbones, and makes every answer auditable (AgentFinVQA, 2026).
- Converting tables and charts into **structured JSON plus summaries** before retrieval raised multimodal QA accuracy from 37% to 75% on SEC filings (MultiFinRAG, 2025).

---

## 2. Problem Characterization

| Challenge | Why it is hard in finance |
|---|---|
| Long documents | A single 10-Q can have ~120 pages, 275+ tables, and ~200 figures (Morgan Stanley example, MultiFinRAG) |
| Dense, varied charts | Stacked bars, dual-axis (LHS/RHS) combos, waterfalls, candlesticks, pie/donut charts, fan charts, forecast periods (FY24F/FY26E) |
| Numeric precision | One misread value can change a decision. Units (mn/bn, %, bps), fiscal-year shifts, and restatements all matter |
| Cross-modal joins | The answer often needs text, a table, *and* a chart (e.g., "Lighting department" → product line "Decor" → table value) |
| Visual failure modes | Legend/color confusion, picking the total bar height instead of one segment, axis misreads, misleading charts |
| Document quality | Scanned or photographed pages, very large pages, bilingual reports |
| Regulation / privacy | Client data often can't leave the premises, and answers must be traceable |

**Main failure modes found in the research:**

- **AgentFinVQA error analysis:** question misunderstanding, legend confusion, and value-extraction errors cause about **two-thirds** of chart-QA failures. These are also the errors the verifier is *least* likely to catch.
- **FinDocMRE "Analyst–Calculator Dichotomy":** models write good financial narratives but compute poorly. The best model reaches only **37.8%** on approximate numeric estimation from charts, against 62.6% for human experts.
- **FinixDoc (Ant Group):** clean-benchmark parsing scores are saturated. Real-world performance falls off on low-quality and very large pages. The industrial rule is **"better omission than error."**

---

## 3. Recommended Architecture

```mermaid
flowchart TB
    subgraph ING["1 · Ingestion & Parsing"]
        A[PDF / Image / Office file] --> B[Render pages + native text extraction<br/>PyMuPDF / pdfplumber]
        B --> C[Layout detection<br/>PP-DocLayout / DocLayout-YOLO]
        C --> D1[Text blocks]
        C --> D2[Tables]
        C --> D3[Charts / Figures]
        D2 --> E2[Table parser VLM<br/>→ HTML/JSON + cell bboxes]
        D3 --> E3[Chart Understanding Module]
    end

    subgraph CUM["2 · Chart Understanding Module"]
        E3 --> F1[Chart-type classifier]
        F1 --> F2[OCR: title, axes, ticks, labels, legend]
        F2 --> F3[Legend grounding<br/>series → colour / style]
        F3 --> F4[Chart-to-table derendering VLM<br/>fine-tuned]
        F4 --> F5[Deterministic checks<br/>pixel/colour-area, axis-scale fit,<br/>sum & unit invariants]
        F5 --> F6[(Chart record:<br/>JSON table + summary +<br/>crop + confidence)]
    end

    subgraph IDX["3 · Knowledge Store"]
        G1[(Text/table chunk index<br/>dense + BM25)]
        G2[(Page/region image index<br/>ColQwen late-interaction)]
        G3[(Structured fact store<br/>DuckDB/Postgres: entity, metric,<br/>period, value, unit, source bbox)]
    end

    D1 --> G1
    E2 --> G1 & G3
    F6 --> G1 & G2 & G3
    B --> G2

    subgraph QA["4 · Reasoning & Verification"]
        Q[User question] --> P[Planner<br/>decompose, classify, pick modalities]
        P --> R[Hybrid retrieval + reranker<br/>→ top evidence regions]
        R --> S[Reasoner VLM<br/>cropped images + tables + text]
        S <--> T[Tools: Python calc, SQL over fact store,<br/>chart re-inspection]
        S --> V[Independent verifier VLM<br/>CONFIRM / REVISE + confidence]
        V --> O[Answer + citations + evidence crops<br/>+ audit packet]
        V -->|low confidence| H[Human review queue]
    end

    G1 & G2 & G3 --> R
```

### 3.1 Layer 1: Ingestion & Document Parsing

| Component | Recommended choice | Notes |
|---|---|---|
| Page rendering & native text | **PyMuPDF** (render at ~110–150 DPI) | FinDocMRE found accuracy levels off above ~110 DPI. Use native PDF text wherever it exists; it is exact, so don't OCR it |
| Layout detection | **PP-DocLayout** (v2/v3) or DocLayout-YOLO | Finds text, table, chart, header, footnote, and caption regions with bounding boxes |
| Full-page parsing (text + tables) | **PaddleOCR-VL-1.6 / MinerU2.5 / GLM-OCR** (≈1B params) for clean digital PDFs; a **Qwen3-VL-4B** parser fine-tuned FinixDoc-style for scans and photos | Small dedicated parsers lead OmniDocBench (~95–96%). General VLMs hold up better on degraded inputs (FinixDoc) |
| Very large pages | Split-then-merge tiling | FinixDoc got 92% parse success vs. 68% for Qwen3-VL-235B single-pass |
| Table output | HTML/JSON with cell bounding boxes, row/column headers, units, period | Run consistency checks: row sums, subtotal invariants, unit sanity |

**Design rule:** every extracted fact keeps a **provenance pointer** of `(doc_id, page, bbox, extractor, confidence)`. Auditability and citations depend on it.

### 3.2 Layer 2: Chart Understanding Module (the core of this project)

This is where the most custom work goes. It is a staged pipeline over each chart crop:

1. **Chart-type classifier.** Labels include line, bar, stacked bar, combo/dual-axis, pie/donut, waterfall, scatter, candlestick, area, and table-as-image. A small ViT/SigLIP classifier fine-tuned on synthetic and real charts is enough. The type sets which prompts and tools run next.
2. **Structured OCR.** One focused VLM call returns title, axis labels, tick values, legend entries, data labels, footnotes, and units as JSON. AgentFinVQA showed that putting this in front of the reasoner stops it from misreading labels.
3. **Legend grounding.** Map each series to its color (RGB/HSV), line style, and marker. Inject this map as a hard constraint ("do not reassign colors"). This targets the #2 failure category.
4. **Chart-to-table derendering.** A fine-tuned VLM outputs the underlying data table, following the approach of DePlot, MatCha, UniChart, and ChartGemma, built on a modern backbone. This is the **most valuable component to fine-tune** (see §5).
5. **Deterministic cross-checks**, run without GPU:
   - **Axis calibration:** fit a pixel→value mapping from OCR'd tick positions, then re-estimate bar heights and line points geometrically. Compare against the VLM's values.
   - **Color-area / pixel counting** for stacked bars and pies (AgentFinVQA's OpenCV HSV-mask tool).
   - **Invariant checks:** pie segments sum to ~100%, stacked segments sum to the total label, printed data labels override estimates.
6. **Chart record output:** `{chart_type, title, axes, units, period_range, series:[{name, color, points:[{x, y, source: label|estimate, conf}]}], summary_text, crop_uri, page, bbox}`.

When an explicit data label is printed on the chart, it **always wins** over a visual estimate. Values marked `estimate` carry a tolerance and are reported to the user as approximate.

### 3.3 Layer 3: Knowledge Store & Retrieval

Use three complementary indexes:

| Index | Content | Model / tech |
|---|---|---|
| **Text/table chunks** | Semantic text chunks, table JSON, chart summaries | Dense embeddings (e.g., bge-m3 / gte / Qwen3-Embedding) + **BM25** hybrid. Financial queries are full of exact terms and tickers |
| **Visual page/region index** | Page images and chart crops | **ColQwen / ColPali-family late-interaction** retrievers. Per ViDoRe V3, newer multi-vector models such as nemotron-colembed-vl lead the benchmark. Multi-vector beats single-vector on dense financial pages (ACL 2026 Findings) |
| **Structured fact store** | Normalized facts `(entity, metric, period, value, unit, scale, source)` from tables, charts, and XBRL where available | DuckDB/Postgres, queried by the reasoner through SQL |

**Retrieval flow:**
1. The planner rewrites the query and extracts entities, periods, and metrics.
2. Retrieve candidates from all three indexes in parallel.
3. Fuse with reciprocal rank fusion, then rerank with a multimodal reranker.
4. **Escalate by modality.** Use text first, and pull in tables and charts when similarity or coverage is low. This is MultiFinRAG's tiered fallback, which cuts tokens by 40–60%.
5. Send the reasoner **cropped regions at native resolution**, not full pages.

### 3.4 Layer 4: Reasoning, Tools & Verification

- **Planner.** A text-only LLM call. It classifies the question (lookup / compare / compute / trend / narrative / multi-select), lists evidence to gather, and checks answerability. For multiple-choice questions it tells the reasoner to check **each option on its own**. In AgentFinVQA, multi-select support alone added +23 pp.
- **Reasoner VLM.** Gets crops, chart records, table JSON, and text snippets, and produces a draft answer with citations.
- **Tools, which are mandatory for numbers:**
  - Python sandbox for all arithmetic: growth rates, CAGR, weighted averages, ratios.
  - SQL over the fact store for multi-period and cross-document joins.
  - `reinspect_chart(crop, region, question)` for zoom-in re-reading.

  Models shouldn't do arithmetic in their heads. That is where FinDocMRE shows the largest gap to humans.
- **Verifier.** A separate VLM call sees the image plus the draft and returns CONFIRM or REVISE with a confidence score. Gate revisions with low confidence (<0.75 in AgentFinVQA) so weaker models don't over-revise. Qwen3.6-27B's verifier revised 41% of answers, and many of those revisions were wrong.
- **Abstention.** When evidence is unreadable, answer "cannot determine from document" rather than guessing ("better omission than error").
- **Audit packet.** One JSON record per answer: inputs, each stage's outputs, tool traces, model versions, timestamps, and evidence bounding boxes, following AgentFinVQA's "Model Evaluation Packet". AgentFinVQA caught a silent bug through these traces.

---

## 4. Model Selection

Pick backbones by deployment constraint. All of these can be swapped, so keep a model-agnostic backend layer (vLLM / OpenAI-compatible endpoints).

| Role | On-premise / open-weight | API / frontier option | Notes |
|---|---|---|---|
| Layout + page parser | PaddleOCR-VL-1.6, MinerU2.5-Pro, GLM-OCR (~1B); Qwen3-VL-4B fine-tune for scans | — | Small, fast, cheap. Run at ingest time |
| Chart derenderer | **Qwen3-VL-8B** (or 4B) with LoRA fine-tune | — | Highest-ROI fine-tune target |
| Reasoner / verifier | **Qwen3-VL-30B-A3B** (MoE, cheap to serve) → **Qwen3-VL-235B-A22B** for max quality; Qwen3.6-27B-FP8 fits one A100-80G | Gemini 3.x Pro/Flash, GPT-5.x, Claude Opus/Sonnet 5.5 | On FinDocMRE, Qwen3-VL-235B (57.7) comes close to proprietary models (Gemini-3.1 Pro 64.1) |
| Visual retriever | ColQwen2.5 / nemotron-colembed-vl / similar ViDoRe leaders | — | Multi-vector |
| Text embedder + reranker | bge-m3 / Qwen3-Embedding + bge-reranker / Qwen3-Reranker | Cohere/Voyage | Fine-tune contrastively on finance QA pairs later |

Generation matters more than size. Qwen3-VL-30B outperformed Qwen2.5-VL-72B by about 14 points on FinDocMRE. Re-check leaderboards (OmniDocBench, ChartQA Pro, FinMME, ViDoRe) before you commit, because this field changes monthly.

---

## 5. Training & Data Strategy

Start with zero-shot prompting plus the pipeline. It gives a strong baseline before any training. Then fine-tune in this order:

### 5.1 Chart-to-table derendering (highest priority)
- **Synthetic data at scale.** Pull real financial series from SEC **XBRL** company facts, FRED, and public market data. Render them with matplotlib/plotly/Vega in **financial house styles**: dual axes, stacked bars, waterfalls, FY-forecast suffixes, mn/bn units, varied palettes, data labels on and off. Every rendered chart has an exact ground-truth table at no cost.
- **Real data.** ChartQA / ChartQA Pro, PlotQA, FinMME train splits, and charts cropped from 10-K/annual reports. Where possible, pair them with values stated in the text or tables of the same filing.
- **Method.** LoRA SFT on (chart → JSON table). Follow with **RL using verifiable rewards** (GRPO-style), where reward = relative numeric error + schema validity + legend-assignment correctness. FinixDoc reported gains from RL with domain-specific composite rewards over SFT alone.

### 5.2 Financial chart/document QA reasoning
- SFT on financial chart QA with reasoning traces (FinMME, FinChart-Bench, MME-Finance train splits, plus synthetic QA from your rendered charts).
- RL with numeric-tolerance rewards on compute questions, including tool calls in the trajectory.
- Include **misleading-chart** examples (truncated axes, inverted scales). VizDAGuide (2026) shows DAG-structured supervision helps small VLMs here.

### 5.3 Parser robustness (if scans or photos matter)
- FinixDoc recipe: homoglyph-aware contrastive learning for financial glyphs (e.g., confusing digits, ",", "."), RL with field-level rewards, and a human-in-the-loop "data factory" with confidence-based review.

### 5.4 Retrieval
- Contrastive fine-tuning of the text and visual retrievers on (question, evidence page/region) pairs from your own corpus. VisR-RAG-Fin and VELD-QA are useful sources of evidence-grounded supervision.

**Data governance:** keep a strict document-level split (no page from a test filing appears in training), and track filing year so you can test temporal generalization.

---

## 6. Evaluation Plan

| Capability | Benchmarks | Metric |
|---|---|---|
| Page parsing | OmniDocBench, FinixDocBench (released subset), FinCriticalED (fact-level OCR) | Edit distance, TEDS, fact accuracy |
| Chart derendering | ChartQA (RD), synthetic held-out set | Relative number error, RMS-F1 |
| Financial chart QA | **FinMME**, **FinChart-Bench**, ChartQA Pro, Chartography, E2A-Bench | Accuracy with numeric tolerance (±5% for estimates, exact for printed values) |
| Document-level multimodal reasoning | **FinDocMRE**, FinMMDocR, FinMTM (multi-turn), UniFinEval | Macro score per question type |
| RAG over full filings | **FinanceBench**, TAT-DQA, **VisR-RAG-Fin**, MultiFinRAG-style in-house set | Retrieval recall@k, end-to-end accuracy |
| Trust & calibration | Confidence Estimation for Financial VLMs (2026), your own review-routing study | ECE, accuracy of confirmed vs. revised answers, abstention precision |

**In-house golden set:** build 300–1,000 QA pairs from your target document types. Split them into text-only, table, chart, and cross-modal questions, mirroring MultiFinRAG's four types, and have domain experts verify them. Check every answer for **unit normalization** ("1 billion" = "1,000 million") with a rule-based scorer, not BLEU or BERTScore.

**Ablations to run:** full page vs. crop; with and without OCR/legend injection; with and without the calculator tool; with and without the verifier; derendered table vs. raw image only; each retriever alone vs. fused.

---

## 7. Serving & Infrastructure

- **Inference:** vLLM or SGLang for VLMs, with FP8/AWQ quantization. One A100/H100-80G can serve a 27–30B reasoner. Ingestion models (~1–8B) run on smaller GPUs.
- **Offline ingestion vs. online QA:** parse, derender, and index once per document as a batch job with a queue and workers. The online path then only retrieves and reasons. MultiFinRAG reported ~25 min per 200-page filing on a T4, so plan for batched GPU workers.
- **Storage:** object store for page images and crops, a vector DB with multi-vector support (Vespa, Qdrant, or LanceDB), and Postgres/DuckDB for the fact store.
- **Orchestration:** a plain Python state machine or LangGraph-style graph. Keep stages explicit and log every stage to the audit packet.
- **Privacy:** an open-weight path for on-premise deployment. AgentFinVQA showed the open-weight configuration keeps most of the accuracy gain (+4.8 pp vs. +7.7 pp).

---

## 8. Phased Roadmap

| Phase | Duration | Deliverable |
|---|---|---|
| **0. Baseline** | 2 wks | Golden eval set (≥300 Qs), zero-shot VLM on full pages and on crops, metrics harness |
| **1. Pipeline MVP** | 4–6 wks | Parsing, chart module (prompt-only stages + deterministic checks), hybrid index, planner/reasoner/calculator, citations |
| **2. Verification & audit** | 2–3 wks | Verifier + confidence gate, abstention, audit packets, review UI/queue |
| **3. Fine-tuning** | 6–8 wks | Synthetic chart factory, LoRA SFT derenderer, then RL; retriever fine-tune |
| **4. Hardening** | ongoing | Scan robustness, very large pages, cross-document/time-series queries, multilingual, monitoring and drift evaluation |

**Success criteria (suggested):** at least +15 pp over a zero-shot frontier VLM on the in-house set, at least 90% accuracy on printed-value lookups, a ±5% estimate tolerance hit rate above 70%, and **zero uncited numeric answers**.

---

## 9. Alternatives Considered

| Option | Verdict |
|---|---|
| **Train a monolithic multimodal model from scratch** | ❌ Data- and compute-prohibitive, with no auditability. Fine-tuned open VLMs already beat it in practice |
| **Pure OCR → text-only LLM RAG** | ❌ Loses chart semantics. MultiFinRAG's text-only baseline scored **0%** on image questions and ~3–6% on table questions |
| **Send whole PDF to a frontier VLM** | ⚠️ A good baseline, but it plateaus below 65 on FinDocMRE, is expensive per query, offers no on-premise option, and is weak on numbers |
| **Pure visual RAG (ColPali + VLM, no extraction)** | ⚠️ Strong retrieval, but no structured facts for calculation or cross-document SQL. Use it as one of the three indexes, not the whole system |
| **Hybrid agentic pipeline (recommended)** | ✅ Best accuracy, auditable, model-agnostic, and runs on-premise |

---

## 10. Key Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Hallucinated numbers | Provenance-required answers, a calculator tool, a verifier, abstention, and printed labels overriding estimates |
| Legend/series confusion | Legend-grounding stage, color-area tool, and a compliance check that the answer names its series |
| Verifier over-correction on weaker models | Confidence gate. Use the stronger model for verification |
| Benchmark ≠ production | In-house golden set from your real documents. Test scans and very large pages explicitly (FinixDoc capability matrix) |
| Fast-moving model landscape | Backend abstraction. Re-run the eval harness on each new model release |
| Misleading charts | Training on misleading-chart data, plus rules that flag axis truncation and dual-axis scale mismatches |

---

## 11. References

**Financial multimodal benchmarks & systems**
- FinDocMRE: Document-Level Financial Multimodal Reasoning Evaluation (2026). https://www.alphaxiv.org/abs/2605.17962
- AgentFinVQA: Deployable Multi-Agent Pipeline for Auditable Financial Chart QA (2026). https://www.alphaxiv.org/abs/2606.19782
- MultiFinRAG: Optimized Multimodal RAG for Financial QA, S&P Global (2025). https://www.alphaxiv.org/abs/2506.20821
- FinixDoc: Rethinking Financial Document Parsing Beyond Saturated Benchmarks, Ant Group (2026). https://www.alphaxiv.org/abs/2608.22842
- LingDT-VL-OCR: Structure-Aware Financial Document Parsing (2026). https://www.alphaxiv.org/abs/2603.11044
- VisR-RAG-Fin: Multimodal RAG over Visually Rich Financial Documents (2026). https://www.alphaxiv.org/abs/2610.24822
- FinMTM: Multi-Turn Multimodal Financial Benchmark (2026). https://www.alphaxiv.org/abs/2602.03130
- UniFinEval (2026). https://www.alphaxiv.org/abs/2601.22162
- Confidence Estimation for Financial VLMs (2026). https://www.alphaxiv.org/abs/2608.06532
- E2A-Bench: Evidence-to-Action Reliability in Financial Chart Reasoning (2026). https://www.alphaxiv.org/abs/2609.14302
- FinCriticalED: Financial Fact-Level OCR (2025). https://www.alphaxiv.org/abs/2511.14998
- MMFCTUB: Financial Credit Table Understanding (2026). https://www.alphaxiv.org/abs/2601.04643
- Staged Continual Adaptation for Japanese Financial Documents (2026). https://www.alphaxiv.org/abs/2610.27904
- Multimodal Financial Foundation Models survey (2025). https://www.alphaxiv.org/abs/2506.01973
- Frontiers in FinTech: Multimodal Foundation Models for Financial Reporting (2026). https://www.alphaxiv.org/abs/2608.22724
- FinMME (ACL 2025); FinChart-Bench (arXiv 2507.14823); MME-Finance (arXiv 2411.03314)

**Charts & documents (general)**
- Chartography: Professional Chart Understanding (2026). https://www.alphaxiv.org/abs/2608.10677
- VizDAGuide: Misleading Chart QA (2026). https://www.alphaxiv.org/abs/2611.03023
- VELD-QA: Visual Evidence Grounding in Long Documents (2026). https://www.alphaxiv.org/abs/2610.20964
- DePlot, MatCha (ACL 2023); UniChart (EMNLP 2023); ChartQA / ChartQA Pro
- ColPali: Efficient Document Retrieval with VLMs. https://arxiv.org/abs/2407.01449
- 3-Pass Pyramid Indexing for Vision-Enhanced Document Retrieval. https://arxiv.org/html/2511.21121v1
- Ovis2.5 Technical Report. https://arxiv.org/pdf/2508.11737
- SynthDocBench. https://arxiv.org/pdf/2607.10400

**Model / tool landscape**
- Roboflow: Best Open-Source OCR Models (2026). https://blog.roboflow.com/best-open-source-ocr-models/
- Hugging Face: Supercharge your OCR Pipelines with Open Models. https://huggingface.co/blog/ocr-open-models
- Labellerr: Best Open-Source VLMs of 2026. https://www.labellerr.com/blog/top-open-source-vision-language-models/
- ColQwen + Vespa hands-on. https://www.analyticsvidhya.com/blog/2024/10/multimodal-retrieval-with-colqwen-vespa/

> **Caveat:** Leaderboard numbers quoted here come from the cited papers and blogs as of late 2026. Some come from preprints or vendor-adjacent sources. Re-check current OmniDocBench, ViDoRe, FinMME, and ChartQA Pro standings before you finalize backbone choices.
