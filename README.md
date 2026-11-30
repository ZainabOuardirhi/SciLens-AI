# SciLens AI

**Trustworthy Multimodal Agentic RAG for Scientific Literature Analysis**



SciLens AI investigates how scientific text, tables and figures can be retrieved and interpreted by a local vision-language model with traceable evidence. It was developed on a five-publication computational pathology corpus and evaluated in a small development pilot. It is not a clinical decision support system.


## Application

SciLens AI provides an interactive interface for scientific
question answering, multimodal evidence inspection and
claim-level verification.

### Research assistant

![SciLens AI interface](assets/research_assistant.png)

### Multimodal scientific reasoning

![Scientific reasoning](assets/scientific_reasoning.png)

### Claim-level evidence verification

![Claim verification](assets/claim_verification.png)

### Experimental evaluation

![Evaluation dashboard](assets/evaluation_dashboard.png)

![Benchmark results](assets/benchmark_results.png)

## Architecture

```mermaid
flowchart TD
 A[PMC publisher resources] --> B[JATS sections, figures, tables]
 B --> C[BGE / FAISS + BM25 / RRF]
 Q[Research question] --> D[Source-constrained router]
 C --> D
 D --> E[Qwen2.5-VL: global image + local crops]
 E --> F[Structured claims and evidence attribution]
 F --> G[Question-aware model verification]
 G --> H[Answer, citations, uncertainty flags]
```

- Source-aware routing isolates explicitly requested figures and tables.
- JATS row/column spans reconstruct hierarchical table structure.
- Overlapping figure tiles complement the full image.
- LangGraph orchestrates retrieval, structured generation, attribution and verification.
- Streamlit exposes live inference, evidence inspection, recorded examples and pilot evaluation.

## Quick start: CPU-only recorded demo

```bash
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py
```

Select **Recorded pilot replay** (default). These are saved model outputs, not new inference. The demo includes five questions and three V2 modes; the evaluation page includes both successful and failed reasoning cases. No model, paper, or image downloads are required. The library shows actual local assets only if present.

## Live inference

Use the original `scilens` Conda environment and place these files in the existing project root, or point `SCILENS_ROOT` at that root. This preserves saved chunks, FAISS index, XML, figures and benchmark outputs. The runtime loads cached models with `local_files_only=True`; it does not rerun benchmarks.

```bash
conda activate scilens
export SCILENS_ROOT=/path/to/existing/SciLens_AI
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Choose **Live local GPU inference**. If a notebook is holding the same GPU models in memory, save its outputs and shut down that kernel first. The app loads models on the first submitted live question. Use VS Code port forwarding for remote access. Keep the service private; no authentication layer is included.

### Installation and corpus preparation

The original runtime used Python 3.11, PyTorch 2.9.1+cu128, an RTX 5090, and Transformers 4.57.6. Install a PyTorch build appropriate for your own GPU; the following was used for the original Blackwell environment:

```bash
conda create -n scilens python=3.11 -y
conda activate scilens
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_corpus.py
hf download Qwen/Qwen2.5-VL-3B-Instruct
python -m streamlit run app.py
```

Check storage and GPU availability before downloading weights. `prepare_corpus.py` retrieves the five PMC publications and their JATS/figure resources, builds scientific chunks and a FAISS index; it refuses to overwrite an existing index. Publisher resource availability/versioning can change. End-to-end corpus reconstruction on a fresh environment remains to be validated. To reconstruct an exact historical run, retain the original local corpus and indexes. Use the same Hugging Face cache when switching between notebook and app.

## Pilot results

| Retrieval method | Hit@1 | Hit@5 | Publication precision@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 80% | 80% | 60% | 0.8000 |
| Semantic | 70% | 80% | 62% | 0.7333 |
| Hybrid RRF | 80% | 90% | 64% | 0.8200 |

Ten development queries, publication-level relevance (not passage-level correctness).

V2 executed all 15 pilot runs (five questions × three modes). On Q01, original agentic RAG recovered 3/4 reference facts; scoped multimodal and scoped agentic RAG recovered 4/4. Both V2 modes recognized CatBoost. Source isolation and tiling changed together, so their separate contributions are not established. Mean V2 latencies were 1.93 s (text), 2.03 s (multimodal) and 5.28 s (agentic), measured on RTX 5090. Not a held-out benchmark.

### Failure analysis and limitations

- Q06: all three recurrence count/percentage pairs were recovered, but four additional numerical statements mislabeled non-recurrence as recurrence (6/10 numerical statements correct).
- Q04: all V2 modes repeated the question rather than answering. The live application adds a basic interrogative-claim validation guard; this and the stricter table instructions are **not yet experimentally validated**. Recorded outputs are unchanged.
- Q09: restricting retrieval to Figure 1 prevents attribution of a methodology-only learning rate to the figure; the agentic response gives generic abstention.
- Same-model verification can repeat generation errors; model support rates are not independent accuracy. No overall QA accuracy or citation correctness is claimed.
- Current RAG uses publisher-provided JATS and images, not validated general-purpose arbitrary PDF extraction. The app does not offer arbitrary PDF upload.

## Repository contents

- `app.py` — Streamlit interface (recorded replay and live GPU modes)
- `engine.py` — standalone retrieval, VLM reasoning and LangGraph verification runtime
- `prepare_corpus.py` — reconstruct the pilot corpus and FAISS index
- `evaluation/questions.json` — original ten pilot questions and reference facts
- `evaluation/pilot_replay.json` — recorded V2 pilot outputs

## Data and licensing

Corpus sources: [PMC9177850](https://europepmc.org/articles/PMC9177850), [PMC9643479](https://europepmc.org/articles/PMC9643479), [PMC10858881](https://europepmc.org/articles/PMC10858881), [PMC11582649](https://europepmc.org/articles/PMC11582649), [PMC10796367](https://europepmc.org/articles/PMC10796367). The corpus contains 23 annotated figures, 10 tables and 85 sections. Data are acquired from the PMC public cloud distribution. Article-specific reuse licenses apply. No raw papers, images, model weights or private university files are distributed here. Code licensing is pending.
