# ⚖️ Smart Regulator

**Ask a question about India's IFSC financial regulations. Get a plain-English answer, the sections it came from, and a quote checked against the source text. All inference runs on your own hardware.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE_streaming-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local_inference-000000?logo=ollama&logoColor=white)
![React](https://img.shields.io/badge/React_19-Vite-61DAFB?logo=react&logoColor=black)

[The problem](#the-problem) · [What it does](#what-it-does) · [How it works](#how-it-works) · [Engineering highlights](#engineering-highlights) · [Results](#results) · [Quickstart](#quickstart) · [Limitations](#known-limitations)

---

## The problem

Inside India's International Financial Services Centres, such as GIFT City, one body does the work of four. The IFSCA Act, 2019 gives the International Financial Services Centres Authority the powers of the **RBI, SEBI, IRDAI and PFRDA**, exercised under **14 separate Acts**. On top of those sit IFSCA's own regulations for banking, fund management, capital markets, TechFin and more.

So a simple question, like *"Can we offer better terms to a co-investment portfolio?"*, is slow to answer:

- **The rule is scattered.** The condition is in one section, the exception in a proviso, and the key term is defined somewhere else.
- **The text keeps changing.** Amendments substitute, insert and omit clauses, so the first match may no longer be the law.
- **A nearly right answer is dangerous.** A misread threshold or an invented quote becomes a compliance failure.
- **The documents can be confidential.** Internal policies often can't be pasted into a third-party AI service.

Standard RAG handles this badly. Fixed-size chunking cuts clauses in half, and a clause such as *"(c) honesty"* means nothing once it is separated from the *"Fit and Proper Requirements"* heading above it.

**Smart Regulator treats a regulation as a legal hierarchy with relationships between its parts, not as a bag of text chunks.**

## What it does

| | Feature | What you get |
|---|---|---|
| 💬 | **Q&A assistant** | Streamed answers with a summary, the details, a verbatim quote, and a side panel showing the source sections |
| 🛡️ | **Compliance audit** | Upload a policy PDF. Each passage is checked against the relevant regulations and marked `COMPLIANT`, `NON_COMPLIANT` or `NEEDS_REVIEW`, with a rationale and excerpts |
| ⚙️ | **Admin dashboard** | Upload new regulations, watch ingestion logs live, and inspect the corpus |

### Example

A recorded response from the evaluation run in [`tests/eval_results.json`](tests/eval_results.json), lightly trimmed:

> **Q: What conditions must an FME satisfy when creating a segregated portfolio for co-investments within a restricted scheme?**
>
> **Key requirements**
> - The FME must ensure that investments by segregated portfolios are on terms no more favorable than those offered to the common portfolio.
> - Appropriate disclosures must be made in the placement memorandum regarding the creation of the segregated portfolio.
>
> **Verbatim quote**
> *"The FME shall ensure that:- (a) The investments by such segregated portfolios shall, in no circumstances, be on terms more favourable than those offered to the common portfolio of the restricted scheme; and (b) Appropriate disclosures have been made in the placement memorandum regarding creation of segregated portfolio."*

## How it works

### 1. Ingestion: from PDF to a legal tree

```mermaid
flowchart LR
    A[Regulation PDF] --> B[Docling<br/>layout parsing]
    B --> C[Hindi block<br/>filter]
    C --> D[Classifier and<br/>boundary SLMs]
    D --> E[AST builder<br/>and auditor]
    E --> F[Relationship<br/>extractor]
    F --> G[Embeddings]
    G --> H[(PostgreSQL<br/>+ pgvector)]
    H --> I[Reference<br/>resolver]
    I --> H
```

Each document becomes a tree of up to six levels: `Document → Chapter → Section → Subsection → Clause → Subclause`. Every node carries its full breadcrumb. Typed edges (`REFERS_TO`, `DEFINES_TERM`, `SUBSTITUTES`, `INSERTED_BY`, `OMITTED_BY`) record how provisions relate, with effective dates where the text gives them.

### 2. Answering: retrieve small, read whole

```mermaid
flowchart TD
    Q[User question] --> A["<b>A. Expand</b><br/>3 alternative phrasings"]
    A --> B["<b>B. Hybrid search</b><br/>HNSW vectors + full-text, fused with RRF"]
    B --> C["<b>C. Section rollup</b><br/>clause → whole section, plus references and definitions"]
    C --> T["<b>Temporal filter</b><br/>swap substituted clauses, drop omitted ones"]
    T --> D["<b>D. Rerank</b><br/>cross-encoder keeps the top 3 sections"]
    D --> E["<b>E. Assemble context</b><br/>split into batches at 12,000 characters"]
    E --> F["<b>F. Generate</b><br/>stream the answer, map-reduce on overflow"]
    F --> V["<b>Quote check</b><br/>replace any quote not found in the sources"]
    V --> R[Answer + citations + stage timings]
```

One typed `QueryPipelineContext` object passes through every stage, so each step can be timed, traced and tested separately. There is no orchestration framework. The flow is linear, so plain async Python is enough.

## Engineering highlights

**Hierarchical section rollup.** Clause-level search is precise but loses context. Search therefore matches individual clauses, then recursive SQL climbs to the parent section and rebuilds it in full. The model reads a complete rule, provisos included.

**Hybrid retrieval in a single SQL query.** Vector rankings for the original question and its expansions are combined with PostgreSQL full-text results by Reciprocal Rank Fusion. Hierarchy, relationships, vectors and keyword search all live in one ACID database.

**Hallucinated quotes are caught at runtime.** The generator holds back the quote section while streaming and compares it with the retrieved text. If the quote isn't there, it is replaced with actual source text before the user sees it.

**Reranking beyond the 512-token limit.** Long sections are split into overlapping 380-token windows, and each window keeps its breadcrumb. Scores are then combined as `0.7 × best + 0.3 × average of top 2`, which rewards a strong match without ignoring the rest of the section.

**Small models with narrow jobs.** Four prompt-specialised Llama 3.2 3B models handle classification, boundary detection, relationship extraction and query expansion. Their JSON output is validated with Pydantic, and a failed response is sent back once with the error so the model can correct itself.

**A generator tuned for the domain.** SaulLM-7B, a legal-domain model, is fine-tuned with LoRA on Apple MLX using RAFT-style data. Each example mixes the right clause with distractors, and about 18% leave the answer out so the model learns to say "I do not know". The result is quantised to a Q4_K_M GGUF for Ollama.

**Self-auditing ingestion.** Empty nodes, broken parent links and text loss above 15% are flagged for repair instead of silently entering the index.

### Tech stack

| Layer | Technology |
|---|---|
| Parsing | Docling, pypdf |
| Storage and search | PostgreSQL 16, pgvector (HNSW), `tsvector` full-text search |
| Embeddings | `snowflake-arctic-embed2` (1024 dimensions) |
| Reranker | `mixedbread-ai/mxbai-rerank-large-v1` on CUDA, MPS or CPU |
| Generation | Fine-tuned SaulLM-7B, falling back to Llama 3.2 3B, served by Ollama |
| Fine-tuning | MLX LoRA, llama.cpp quantisation |
| Backend | FastAPI, asyncpg, Pydantic, structlog, Server-Sent Events |
| Frontend | React 19, React Router, Vite |
| Evaluation | Golden dataset, Mistral-Nemo 12B as judge |

## Results

Answers are scored by a separate model against reference answers.

| Metric | Baseline, 16 June 2026<br/>(91 questions) |
|---|---:|
| Faithfulness | **83.1%** |
| Context recall | **96.5%** |
| Answer relevance | **91.9%** |
| Citation precision | **95.7%** |
| Recall@10 | **73.6%** |

## Quickstart

**You need** Python 3.11, [uv](https://docs.astral.sh/uv/), Node.js 20.19+, Docker, and [Ollama](https://ollama.com).

**1. Clone and install**

```bash
git clone https://github.com/Zemotacqy/Smart-Regulator-V2.git
cd Smart-Regulator-V2

uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

**2. Start the database** (the schema is applied on first start)

```bash
docker compose up -d db
echo 'DATABASE_URL=postgresql://sr_app:sr_password@localhost:5432/smart_regulator' > .env
```

**3. Prepare the models** (with Ollama running)

```bash
ollama pull snowflake-arctic-embed2
bash scripts/compile_modelfiles.sh --skip-saul
```

The fine-tuned weights are not in this repository. Without them, the app falls back to `llama3.2:3b`, so expect weaker answers than the fine-tuned model gives.

**4. Load the bundled regulations**

```bash
python scripts/ingest_dumps_v3.py
```

This creates 2,135 nodes from six documents. ⚠️ It clears any documents already in the database.

**5. Run it**

```bash
uvicorn backend.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open **http://localhost:5173**. The first backend start downloads the reranker from Hugging Face.

<details>
<summary><b>Bundled corpus</b></summary>

| Document | Nodes |
|---|---:|
| IFSCA (Fund Management) Regulations, 2025 | 1,208 |
| IFSCA (Capital Market Intermediaries) Regulations, 2025 | 479 |
| IFSCA (TechFin and Ancillary Services) Regulations, 2025 | 160 |
| IFSCA (Employees' Service) Regulations, 2020 | 115 |
| IFSCA (Banking) Regulations, 2020 | 115 |
| IFSCA Act, 2019 | 58 |

</details>

<details>
<summary><b>Configuration</b></summary>

Set these in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | a local developer database | PostgreSQL connection. Always set this |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `GENERATOR_MODEL` | `ifsca-saullm-7b-ft` | Model that writes answers |
| `MERGE_MODEL` | `ifsca-saullm-7b-ft` | Model that merges overflow batches |
| `EMBEDDING_MODEL` | `snowflake-arctic-embed2` | Must produce 1024 dimensions |
| `RERANKER_DEVICE` | auto-detected | `cuda`, `mps` or `cpu` |
| `GENERATOR_CONCURRENCY_LIMIT` | `4` | Parallel calls when context overflows |
| `GEMINI_API_KEYS` | empty | Only for building training and evaluation data |

</details>

<details>
<summary><b>Useful commands</b></summary>

```bash
# Ingest a new regulation from PDF
python scripts/onboard_document.py --file path/to/regulation.pdf

# Trace a question through each pipeline stage
python scripts/debug_pipeline.py --query "Who must follow the Code of Conduct?"

# List nodes flagged for repair
python scripts/run_node_repair.py --dry-run

# Unit tests (no services needed)
python -m pytest tests/test_ingestion.py

# Evaluation (needs the full stack; overwrites tests/eval_results.json by default)
ollama pull mistral-nemo:12b
python tests/run_eval_judge.py --limit 5 --output /tmp/eval.json
```

</details>

<details>
<summary><b>Fine-tuning the generator (Apple Silicon)</b></summary>

1. `scripts/generate_synthetic_data.py` builds RAFT training pairs from the corpus, using the Gemini API.
2. `scripts/fine_tune_mlx.py` trains the LoRA adapters.
3. `scripts/convert_to_gguf.sh` merges and quantises the model.
4. `scripts/compile_modelfiles.sh` registers it with Ollama.

Save the final model as `models/ifsca-saullm-7b-ft.Q4_K_M.gguf`. Run any script with `--help` for its options, except `convert_to_gguf.sh`, which prints its usage when run without arguments.

</details>

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/qa?query=...&doc_filter=...` | Streams `token`, `citations`, `timings` and `done` events |
| `POST` | `/api/compliance` | Upload a PDF and stream `audit` results |
| `POST` | `/api/admin/ingest` | Queue a regulation PDF for ingestion |
| `GET` | `/api/admin/ingest/logs` | Live ingestion logs |
| `GET` | `/api/admin/documents` | List documents in the corpus |
| `GET` | `/api/admin/stats` | Corpus statistics |
| `GET` | `/health` | Health check |

```bash
curl -N -G http://localhost:8000/api/qa \
  --data-urlencode "query=Does PFRDA have jurisdiction inside an IFSC?"
```

Interactive docs are at `http://localhost:8000/docs`.

## Project structure

```text
backend/
  api/              Q&A, compliance and admin endpoints
  database/         Connection pool and queries
  rag/extraction/   SLM calls and Pydantic schemas
  rag/ingestion/    PDF → AST → audit → reference resolution
  rag/retrieval/    One file per pipeline stage
frontend/           React app
migrations/         PostgreSQL schema
modelfiles/         Ollama model definitions
scripts/            Ingestion, fine-tuning, debugging, load testing
tests/              Tests, golden dataset, evaluation runner
Dumps/              Pre-parsed regulations for the quickstart
documents/          Source PDFs
```

## Known limitations

- **Few cross-references resolve.** On the bundled corpus, 36 of 373 references link to a node. Matching stays within one document and misses forms like "regulation 3(1)(xiii)".
- **Amendment handling needs amendment data.** The temporal filter is implemented, but the bundled corpus has no substitution or omission edges, and links between separate documents aren't resolved yet.
- **Local inference is slow under load.** With 5–20 simultaneous users on one machine, requests queued past 60 seconds.

