# Home & Kitchen RAG Product Assistant

End-to-end local-first Retrieval-Augmented Generation (RAG) assistant for product Q&A.

The project includes:
- Dataset preparation and chunking (`utils/prepare_dataset.py`)
- Embedding generation with `BAAI/bge-m3`
- Vector storage/retrieval in Qdrant
- Prompt assembly and grounded answer generation via Ollama
- Streamlit chat UI (`app.py`)
- Evaluation runner with trace + metrics export (`eval_runner.py`)

![RAG Architecture Lifecycle](images/RAG%20Architecture%20Lifecycle.png)

## 1) Setup and Run

### Prerequisites
- Python 3.10+ (3.11 recommended)
- Qdrant running at `http://localhost:6333` (or your configured URL)
- Ollama running at `http://localhost:11434`
- A pulled Ollama model (default: `llama3`)

### A. Local run (recommended for development)
1. Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3. Create env file:
```bash
cp .env.example .env
```

4. Start local services:
- Qdrant: run your local instance or container mapped to `6333`.
- Ollama:
```bash
ollama serve
ollama pull llama3
```

5. Index data into Qdrant:
```bash
python utils/prepare_dataset.py \
  --input data/data.jsonl \
  --collection home_kitchen_products \
  --qdrant-url http://localhost:6333 \
  --device auto
```

6. Launch Streamlit app:
```bash
streamlit run app.py
```

7. Open UI:
- `http://localhost:8501`

### B. Docker Compose run
1. Prepare env:
```bash
cp .env.example .env
```

2. Start services:
```bash
docker compose up -d ollama qdrant
```

3. Pull model inside compose network:
```bash
docker compose up -d ollama-init
```

4. Build/start app:
```bash
docker compose up -d --build app
```

5. Ingest dataset (inside app container so service DNS works):
```bash
docker compose exec app python utils/prepare_dataset.py \
  --input data/data.jsonl \
  --collection ${QDRANT_COLLECTION:-home_kitchen_products} \
  --qdrant-url ${QDRANT_URL_DOCKER:-http://qdrant:6333} \
  --device auto
```

6. Open UI:
- `http://localhost:8501`

## 2) Environment Variables

Defaults from `.env.example`:

| Variable | Default | Purpose |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint (local mode) |
| `QDRANT_API_KEY` | empty | Optional Qdrant auth |
| `QDRANT_COLLECTION` | `home_kitchen_products` | Collection used for search/upsert |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `llama3` | Generation model |
| `QDRANT_URL_DOCKER` | `http://qdrant:6333` | Internal compose URL |
| `OLLAMA_URL_DOCKER` | `http://ollama:11434` | Internal compose URL |

## 3) Data Ingestion and Indexing

`utils/prepare_dataset.py` performs:
- JSONL reading (`utf-16` fallback to `utf-8(ignore)`)
- Field cleaning/normalization
- Product document assembly with labeled sections
- Section-aware chunking (`target=700`, `max=1100`, `overlap=100` words)
- Embedding generation using `BAAI/bge-m3`
- L2 normalization of vectors
- Batched upsert into Qdrant with retry

### Example ingestion command
```bash
python utils/prepare_dataset.py \
  --input data/data.jsonl \
  --collection home_kitchen_products \
  --qdrant-url http://localhost:6333 \
  --batch-size 64 \
  --upsert-batch 256 \
  --device auto
```

### Useful ingestion flags
- `--max-records N`: test with a subset
- `--recreate-collection`: drop/recreate collection before indexing
- `--summary-examples N`: print example points after run

## 4) Run Evaluation

The evaluator calls `rag_pipeline.answer(..., return_trace=True)`, computes retrieval/citation/answer metrics, and exports JSONL + CSV.

```bash
python eval_runner.py \
  --eval_path data/evaluation_set.jsonl \
  --top_k 5 \
  --out_dir runs \
  --show_failures 5
```

Outputs:
- `runs/eval_run_<timestamp>.jsonl` (full traces)
- `runs/eval_results_<timestamp>.csv` (flat metrics table)

## 5) Architecture and Lifecycle

### Runtime flow
1. User asks question in Streamlit (`app.py`)
2. Query embedding generated (`SentenceTransformer`)
3. Qdrant semantic retrieval (`top_k`)
4. Prompt built from indexed chunks with numbered context blocks
5. Ollama generates answer from context-only prompt
6. Citation enforcement/extraction returns source references
7. UI renders answer and source list

### Code separation
- `rag_pipeline.py`: reusable retrieval + generation core
- `app.py`: UI wrapper around pipeline concepts
- `utils/prepare_dataset.py`: ETL/chunk/embed/upsert
- `eval_runner.py`: offline benchmarking/diagnostics

This separation keeps the RAG core reusable for CLI, tests, and batch evaluation without coupling to Streamlit UI concerns.

## 6) Technology Choices - Justification Report (RAG Product Assistant)

### Primary language: Python
### Why it fits this project
- End-to-end RAG workflow needs ETL/chunking, embedding, vector search, prompt assembly, and generation.
- Python has mature libraries for each step: `sentence-transformers`, `qdrant-client`, `streamlit`, `requests`.
- Fast experimentation on chunking/prompt/retrieval settings.
- Easy local run now and containerization later.

### Primary advantages
- Strong ML/NLP ecosystem and community
- Rapid prototyping and integration speed

### Alternative considered: JavaScript/TypeScript (Node.js)
### Why not chosen
- Embedding and Torch-oriented workflows are more mature in Python.
- Current pipeline already depends on PyTorch/SentenceTransformers batching/device behavior.

### Vector database: Qdrant
### Why it fits this project
- Persistent semantic index with rich payload retrieval.
- Good fit for "vector search + metadata return" over product chunks.
- Cosine similarity support aligns with L2-normalized vectors.
- Easy local operation on `localhost:6333`, with production path if needed.

### Primary advantages
- Strong payload/filter model for future constraints (category/price/brand)
- Good Python client ergonomics
- Solid ANN performance for chunk-level product indexing

### Alternative considered: FAISS
### Why not chosen
- FAISS is excellent for raw nearest-neighbor search but lacks built-in metadata persistence/filtering and multi-user operational features.

### Embedding model: `BAAI/bge-m3` via SentenceTransformers
### Why it fits this project
- Strong general semantic retrieval for mixed product text (title/features/description/details).
- Same embedding stack used consistently at ingestion and query time.
- Device handling (CPU/CUDA) and batching are straightforward.

### Primary advantages
- High retrieval quality for product QA
- Good local GPU support

### Alternative considered: `text-embedding-3-*`
### Why not chosen
- External API dependency, ongoing cost, and data egress.
- Project is intentionally local-first (Qdrant + Ollama).

### LLM runtime: Ollama
### Why it fits this project
- Local HTTP generation endpoint (`/api/generate`) with low setup overhead.
- Easy model switching via `OLLAMA_MODEL`.
- Supports privacy-preserving local inference and stable prototyping.

### Alternative considered: vLLM / TGI
### Why not chosen
- Higher operational complexity than needed for this interactive prototype.

### Chosen LLM: `llama3`
### Why it fits this project
- Good instruction-following and summarization quality for grounded catalog QA.
- Works with context-constrained prompt strategy.

### Alternative considered: Mistral/Mixtral
### Why not chosen
- Potentially heavier local footprint depending on hardware.

### UI framework: Streamlit
### Why it fits this project
- Fast chat UI + sidebar configuration with minimal boilerplate.
- Session state is enough for history and source rendering.

### Alternative considered: React + FastAPI
### Why not chosen
- More engineering overhead than needed for current scope.

### HTTP client: `requests`
### Why it fits this project
- Synchronous single-request generation pattern is simple and reliable.
- Clear timeout/status-based error handling.

### Alternative considered: `httpx`
### Why not chosen
- Async complexity offers limited benefit for single-user Streamlit loop.

### Numerical layer: NumPy + explicit L2 normalization
### Why it fits this project
- Consistent cosine behavior at ingestion and query time.
- Avoids embedding-library/version-specific normalization quirks.

### Chunking strategy: section-aware, word-targeted (`700/1100/100`)
### Why it fits this project
- Preserves semantically related product fields together.
- Overlap protects boundary information loss.
- Better grounding than full-document embeddings while controlling prompt size.

### Citation strategy: inline indices (`[1]`, `[2]`) + extraction
### Why it fits this project
- Lightweight, model-agnostic grounding.
- Enables source traceability in both UI and evaluation traces.

### Alternative considered: strict structured citations (tool calls/JSON schema)
### Why not chosen
- More parsing/runtime complexity than needed for current prototype.

## 7) Data Representation and Document Preparation

### Raw JSON to structured document
Each product record is parsed field-by-field:
- `title`
- `store` (brand)
- `price`
- `average_rating`
- `rating_number`
- `categories`
- `features`
- `description`
- `details`

Records that produce very short content (under ~50 chars after assembly) are dropped as low-information.

### Field combination strategy
Fields are merged using labeled sections, not raw concatenation:
- `Title:`
- `Brand:`
- `Price:`
- `Categories:`
- `Features:`
- `Description:`
- `Additional details:`

Formatting details:
- Major sections separated by double newlines.
- Feature items preserved as line bullets.
- Category hierarchy joined with ` > `.
- `details` flattened to `key=value` pairs with value truncation (220 chars).
- Empty/null values omitted.

### Noise handling pipeline
1. HTML entity decode (`html.unescape`)
2. HTML tag stripping (`re.sub(r"<[^>]+>", " ", text)`)
3. Whitespace normalization (including NBSP replacement)
4. Numeric parsing with fallback for malformed values
5. Detail value truncation (220 chars)
6. Empty/null field purge

### Example processed product document
```text
Title: Stainless Steel French Press Coffee Maker 34oz

Brand: BrewMaster

Rating: 4.5/5 (2,340 ratings)

Price: $29.99

Categories: Home & Kitchen > Kitchen & Dining > Coffee Accessories

Features:
- Double-wall insulated stainless steel construction
- 4-level filtration system prevents grounds in your cup
- Dishwasher safe and BPA-free
- Makes up to 8 cups of coffee or tea

Description: This premium French press is designed for coffee enthusiasts who demand a rich, full-bodied brew every time. The double-wall vacuum insulation keeps your coffee hot for hours.

Additional details: Material=Stainless Steel; Capacity=34 Fluid Ounces; Item Weight=1.8 Pounds; Dimensions=6.3 x 4.1 x 9.2 inches
```

### Chunking rationale
- Target chunk size: `700` words (soft target)
- Max chunk size: `1100` words (hard cap)
- Overlap: `100` words

Trade-offs considered:
- Context preservation vs retrieval specificity
- Granularity vs redundancy
- Boundary coverage vs index size
- Section-aware splitting vs naive fixed windows

### Deterministic IDs
- Product ID: uses `parent_asin` or UUID5 fallback
- Chunk ID: UUID5 based on `parent_asin + chunk_index`

This ensures repeatable ingestion and safe re-indexing without duplicate drift.

## 8) Prompting and Grounding Strategy

- Prompt explicitly constrains the model to provided context.
- Model is instructed to avoid uncited factual claims.
- Answer post-processing checks citations and appends fallback references when needed.
- Evaluation extracts citations from:
  - bracket indices (`[k]`)
  - emitted citation objects
  - explicit ASIN mentions in answer text

## 9) Repository Layout

```text
.
|- app.py
|- rag_pipeline.py
|- eval_runner.py
|- utils/prepare_dataset.py
|- data/
|  |- data.jsonl
|  |- evaluation_set.jsonl
|- runs/
|- images/
|  `- RAG Architecture Lifecycle.png
|- docker-compose.yml
|- Dockerfile
|- requirements.txt
`- .env.example
```

## 10) Failure Analysis

### 10.1 Aggregate Evaluation Snapshot

With the trace file (`eval_run_*.jsonl`), failure analysis is grounded in concrete evidence: retrieved chunks, final prompts, model responses, and emitted citations.

The system was evaluated on 20 queries across mixed intents:

| Metric | Result |
|---|---|
| Retrieval Hit@5 | 0.85 |
| Avg Context Precision@5 | 0.19 |
| Answer Accuracy (correct) | 0.50 |
| Citation Accuracy | 0.85 |
| Hallucination Rate | 0.15 |

Interpretation:
- Retrieval hit rate is strong, but context precision is low.
- This means relevant documents are often found, but mixed with noisy chunks.
- That noise propagates into generation and citation quality.

### 10.2 Trace-Based Root Cause Analysis

#### Failure Case 1 - Retrieval Error (Exclusionary Query)
- Example query intent: "Show me coffee makers that do not require paper filters."
- Observed behavior: retriever matched coffee-related terms but still surfaced noisy items because negation/exclusion constraints were weakly captured.
- Root cause: dense-only retrieval favors semantic proximity and can miss logical constraints like "no", "without", or "instead of".
Corrective actions:
- add metadata/attribute-aware filtering for reusable vs disposable features
- add hybrid retrieval (dense + BM25) for stronger lexical control on exclusion phrases
- add reranking to demote near-topic but constraint-violating results

#### Failure Case 2 - Generation Error (Correct Context Ignored)
- Example query intent: reusable liners for air fryers.
- Observed behavior: answer includes partially correct explanation but cites unrelated retrieved items.
- Root cause: retrieval set contained mixed-relevance chunks, and citation behavior did not strictly bind claims to the most relevant evidence.
Corrective actions:
- apply post-retrieval reranking/filtering before prompt assembly
- enforce deterministic citation policies so only evidence-supporting chunks are cited
- add stricter grounding checks that block unsupported claims or citations

#### Failure Case 3 - Citation Attribution Drift
- Observed behavior: final answer quality is acceptable, but citation list includes extra irrelevant sources.
- Root cause: generation and citation extraction allowed broad attribution across retrieved context instead of claim-level evidence linking.
Corrective actions:
- add claim-to-chunk verification before final answer rendering
- keep only citations that directly support explicit factual statements
- fail closed on unsupported claims (remove/flag text instead of citing loosely related chunks)

#### Cross-Case Root Pattern
- Most failures are not pure model failures; they are retrieval-precision and attribution-control failures.
- The highest leverage improvements are retrieval conditioning (filters, hybrid search, reranking) and strict citation guardrails.

## 11) Final Thoughts

The current system is a solid local-first RAG baseline. The next step is to improve retrieval precision, grounding reliability, and interaction depth without overcomplicating deployment.

- Metadata Filtering: add support for filtered search in Qdrant (price range, brand, category, rating) so users can narrow candidates before semantic matching.
- Reranking Layer: add a cross-encoder reranker (for example, `bge-reranker-v2`) after initial retrieval to rescore top-K items and improve precision.
- Hybrid Search: combine dense vector search with sparse keyword search (BM25) to better handle exact product names, model numbers, and ASINs.
- Evaluation Framework: extend automated evaluation with fixed ground-truth QA pairs to track retrieval recall, answer accuracy, and citation correctness across changes.
- Multi-turn Conversation Memory: extend session memory so follow-up queries can reference prior turns (for example, "What about a cheaper one?").
- Guardrails and Hallucination Detection: add post-generation verification so every factual claim maps to retrieved evidence.
- Dynamic Chunk Sizing: adapt chunk granularity to product content density (short entries stay compact, long entries split finer).
- Visual Product Search with VLM: allow image upload and visual-to-text retrieval (for example with LLaVA/GPT-4V style pipelines) to find similar or compatible catalog products.
