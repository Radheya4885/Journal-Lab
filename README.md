# JournalLab — AI-Powered Research Paper Discovery & Companion Platform

> **Live Production App:** **[https://journal-lab.vercel.app](https://journal-lab.vercel.app)**
>
> Discover, analyze, and discuss research papers across **4,900 locally indexed arXiv papers** (hybrid TF-IDF + MiniLM RRF) and **250M+ live open-access works via OpenAlex** — powered by **Groq AI** (`qwen/qwen3.8-27b`), **ElevenLabs voice**, and **live web knowledge search**.

---

## Key Features

- **Dual-Provider Paper Search**
  - **Local Index (`4,900` arXiv papers):** Sub-second hybrid lexical + dense semantic retrieval with **Reciprocal Rank Fusion ($k=60$)**, domain filtering across **18 categories**, and live arXiv Atom API fallback for unindexed arXiv IDs/URLs.
  - **OpenAlex Live (`250M+` Open Access papers):** Toggle directly inside the search bar (or switch from results in one click) to search medicine, physics, biology, engineering, economics, and CS with open-access status badges (`gold`/`green`/`hybrid`/`bronze`), DOIs, citation counts, and PDF links.
- **Per-Paper Research Gaps (Clickable → Groq Explanation)**
  - Every paper card includes a **Research Gaps** button that extracts **4 structured, paper-specific gaps** via Groq JSON mode.
  - Clicking any gap opens a plain-English, 6-section deep explanation grounded in the paper + provider-matched related works (`[arXiv:ID]` for arXiv papers, `[OpenAlex:W...]` for non-arXiv OpenAlex works) with verified citation badges and Markdown copy/download.
- **Lucia — Voice-Enabled AI Research Companion**
  - Launch from the **`✦ Chat with Lucia`** button under **Try:** on the home page or pin any paper with **`✦ Ask Lucia`** on a paper card.
  - Full-abstract (`up to 2,000 chars`) & rich metadata context (authors, year, venue, citations, domains, DOI) across up to **6 papers**, plus automatic context from your active search results.
  - **Multi-turn memory (`20` messages)** with `AbortController` interruption handling so sending a new prompt stops previous audio/requests and pivots immediately.
  - **Live Web & Knowledge Search (`🌐 Web`):** Zero-key grounding via **Wikipedia Action API + DuckDuckGo Instant Answer API** (with optional automatic upgrade to **Google via Serper** or **Tavily** when API keys are set).
  - **Voice In & Voice Out:** Microphone speech input (Web Speech API) and **ElevenLabs TTS** (`eleven_flash_v2_5`, *Sarah* voice) with automatic Chrome-safe browser voice fallback.
- **Parallel Architecture Diagram Extraction**
  - Races **arXiv HTML5** and **Hugging Face Papers** in parallel first, falling back to filtered arXiv source tarballs, optional PDF extraction, or instant abstract-based pipeline schematics (including for non-arXiv OpenAlex works).
  - Compresses images to **WebP** with Vercel Edge CDN caching (`X-Vercel-Cache: HIT`, `~294 ms` repeat loads) and optional Vision AI explanation.
- **Researcher UX Polish**
  - **3D Opening-Book / Page-Turn** CSS loader & modal transitions (GPU-accelerated, `prefers-reduced-motion` aware).
  - Keyword match highlighting, expandable abstracts, `localStorage` Saved Papers drawer, BibTeX export (`.bib` for both arXiv & OpenAlex), and Markdown report downloads (`.md`).

---

## System Architecture

![JournalLab System Architecture](docs/system-architecture.svg)

<details>
<summary>View editable Mermaid source</summary>

```mermaid
flowchart TB
    U["Browser UI (HTML, CSS, JS, WebGL Wave)"] -->|"Static Assets"| VCDN["Vercel Edge Network"]
    U -->|"HTTPS JSON and MP3"| API["FastAPI Serverless (api/index.py, Python 3.12)"]

    API --> RET["Lite Retrieval Engine (10.39 MB, Zero PyTorch)"]
    RET --> TFIDF["Pure-NumPy CSR TF-IDF (69,302 terms)"]
    RET --> EMB["fp16 MiniLM-L6-v2 Embeddings (4,900 x 384)"]
    TFIDF --> RRF["Reciprocal Rank Fusion (k = 60)"]
    EMB --> RRF

    API --> OA["OpenAlex Live Service (250M+ OA Works)"]
    API --> WEB["Web Search Service (Wikipedia, DDG, optional Serper/Tavily)"]
    API --> FIG["Parallel Figure Service (HTML5, HF, Source, WebP, CDN Cache)"]
    API --> RAG["Groq RAG Service (qwen/qwen3.8-27b, fallback gpt-oss-20b)"]
    API --> TTS["ElevenLabs TTS (eleven_flash_v2_5)"]

    RAG -->|"Verified arXiv and OpenAlex Citations"| U
    TTS -->|"Spoken Reply MP3"| U
```

</details>

### Why the Serverless Lite Engine Matters
The original backend lazy-loaded PyTorch + `sentence-transformers/all-MiniLM-L6-v2` on the first `/api/recommend` call, which exceeded Render Free's **512 MB RAM** limit (`502 Bad Gateway` → `503 Server Unavailable`) and exceeded Vercel's serverless bundle limit.

Replacing runtime PyTorch/pandas/scipy/scikit-learn with compact, pickle-free NumPy/JSON artifacts (`scripts/export_lite_artifacts.py`) reduced the deployment drastically:

| Artifact / Metric | Legacy Runtime | Serverless Lite (Production) |
| :--- | :---: | :---: |
| Catalog | `paper_catalog.joblib` (`7.86 MB`, requires `pandas` + `pyarrow`) | `paper_catalog.json.gz` (**`2.76 MB`**, stdlib `json`) |
| TF-IDF Vectorizer | `tfidf_vectorizer.joblib` (`2.67 MB`, requires `scikit-learn`) | `tfidf_vocab.json.gz` (**`0.66 MB`**, pure Python) |
| TF-IDF Matrix | `tfidf_matrix.npz` (`3.32 MB`, requires `scipy`) | `tfidf_matrix_csr.npz` (**`3.48 MB`**, pure NumPy CSR) |
| Semantic Embeddings | `semantic_embeddings.npz` (`6.67 MB`, `fp32`) | `semantic_embeddings_fp16.npz` (**`3.49 MB`**, `fp16`) |
| **Total Runtime Index** | **`20.5 MB` + PyTorch/ML deps (~1.5 GB)** | **`10.39 MB` + slim deps (`36 MB` build cache)** |
| Cold-Start Load Time | OOM crash on 512 MB RAM | **~`0.37 s`** on Vercel Python `3.12` |
| TF-IDF Parity vs `scikit-learn` | Baseline | Max diff **`7.45e-09` – `2.98e-08`** (`top5_match=True`, 5/5) |
| `fp16` vs `fp32` Semantic Parity | Baseline | Max diff **`6.39e-05`** (`top10_match=True`) |

**4-Tier Semantic Scoring Cascade (`backend/retrieval.py`):**
1. **In-catalog arXiv ID query:** Exact precomputed 384-d MiniLM embedding (`exact_precomputed_minilm`).
2. **Optional `HF_TOKEN` configured:** Live `all-MiniLM-L6-v2` encoding via Hugging Face Router API (`hf_inference_minilm`).
3. **Optional `USE_LOCAL_ENCODER=1`:** Local `SentenceTransformer` model on high-RAM machines (`local_minilm`).
4. **Default zero-config mode:** Pseudo-Relevance Feedback (Rocchio centroid) directly in the 384-d MiniLM space (`minilm_semantic_expansion`).

---

## Model & Retrieval Evaluation Results

All evaluation artifacts are stored in `data/artifacts/` and `reports/`.

### 1. Ranking Model Comparison (`data/artifacts/specter2_experiment/rrf_fusion_comparison.csv`)

Corpus: **`4,900` arXiv papers** enriched with Semantic Scholar metadata (`data/arxiv_papers_enriched_semantic_scholar_v1.csv`).  
Models evaluated:
- **Hybrid RRF:** `TfidfVectorizer` + `sentence-transformers/all-MiniLM-L6-v2` (`384`-d) fused via RRF ($k=60$, `candidate_k=50`)
- **Neural Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`max_length=512`, `candidate_k=30`)
- **SPECTER2:** Scientific paper embedding model
- **Fusion Variants:** `Hybrid + SPECTER2` and `Hybrid + Neural + SPECTER2`

| Model | NDCG@10 | MRR | Precision@5 | Strict Precision@5 | Recall@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hybrid RRF (`TF-IDF + MiniLM`) | 0.6918 | 0.9500 | 0.8000 | 0.4600 | **0.4031** |
| **Neural Reranker (`ms-marco-MiniLM-L-6-v2`)** | **0.7099** | **1.0000** | **0.8400** | **0.5000** | 0.3925 |
| SPECTER2 | 0.7049 | 0.9200 | 0.7800 | 0.4400 | 0.3924 |
| Hybrid + SPECTER2 | 0.6901 | 0.9250 | 0.7800 | 0.4600 | 0.3996 |
| Hybrid + Neural + SPECTER2 | 0.7026 | 0.9000 | 0.8000 | 0.4800 | 0.3940 |

### 2. Offline PyTorch Relevance Classifier (`reports/relevance_net_eval.json`)

Architecture (`backend/relevance_net.py`, trained offline via `scripts/train_relevance_net.py`):
`Input(10) → Linear(64) → BN → GELU → Dropout(0.2) → Linear(32) → BN → GELU → Dropout(0.1) → Linear(16) → GELU → Linear(1)`

| Metric | Value |
| :--- | :---: |
| Sample Size (test split) | `240` (`120` pos / `120` neg) |
| Test Loss (BCEWithLogits) | `0.0015` |
| Accuracy / Precision / Recall / F1 / ROC-AUC | `1.0000` |
| Confusion Matrix | `TN=120, FP=0, FN=0, TP=120` |

> *Note:* `RelevanceFFNN` (`models/relevance_net.pt`) is an offline experimental classifier trained on structured query-paper features and is not currently wired into live serverless ranking.

### 3. Production Performance Benchmarks (`https://journal-lab.vercel.app`)

| Endpoint / Operation | Before Optimization | After Optimization |
| :--- | :---: | :---: |
| `2308.15126` figure (first load) | `13.88 s` / `1.38 MB` PNG (`case.png`) | `5.16 s` / **`11.4 KB` WebP** (`arXiv HTML5 Figure`) |
| `2308.15126` figure (CDN repeat) | `13.88 s` | **`294 ms`** (`X-Vercel-Cache: HIT`) |
| `2505.21956` figure | `9.46 s` (`orange_dot.png`) | `3.72 s` / **`88.7 KB` WebP** (real Figure 1) |
| OpenAlex `W2794543671` diagram | Unavailable | **`606 ms`** / `28 KB` overview schematic |
| Local hybrid search (`POST /api/recommend`) | OOM (`502`/`503` on Render) | **`~0.75–0.90 s`** end-to-end |
| Lucia follow-up turn (`POST /api/lucia/chat`) | N/A | **`~1.0 s`** |
| ElevenLabs TTS (`POST /api/lucia/tts`) | N/A | **`200 OK`**, `audio/mpeg` (`eleven_flash_v2_5`) |

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET`, `HEAD` | `/api/health` | Server readiness, paper count, `artifact_mode`, config flags |
| `GET` | `/api/domains` | Supported research domain categories (Edge cached) |
| `POST` | `/api/recommend` | Hybrid search (`source: "local"` or `"openalex"`) |
| `GET` | `/api/openalex/search` | Direct GET live search over 250M+ OpenAlex open-access works |
| `GET` | `/api/papers/{arxiv_id}` | Paper metadata (local catalog + live arXiv API fallback) |
| `GET` | `/api/papers/{arxiv_id}/bibtex` | Formatted BibTeX citation |
| `POST` | `/api/papers/{arxiv_id}/research-gaps` | Extract 4 clickable, paper-specific research gaps (Groq + fallback) |
| `POST` | `/api/papers/{arxiv_id}/research-gaps/explain` | 6-section Groq explanation with verified arXiv/OpenAlex citations |
| `GET` | `/api/papers/{arxiv_id}/figures` | Parallel architecture figure extraction (WebP, Edge cached) |
| `POST` | `/api/papers/{arxiv_id}/figures/explain` | Vision AI diagram explanation (Groq) |
| `POST` | `/api/lucia/chat` | Multi-turn Lucia companion (papers + OpenAlex + live web search) |
| `POST` | `/api/lucia/tts` | ElevenLabs MP3 voice synthesis for Lucia |
| `POST` | `/api/research-gaps` & `/stream` | Multi-paper grounded research gap synthesis (Groq RAG) |
| `POST` | `/api/counter-evidence` | Stress-test candidate gap against overlapping prior art |
| `POST` | `/api/plan-experiment` & `/stream` | 10-section reproducible experiment plan |

Interactive OpenAPI docs: **[https://journal-lab.vercel.app/docs](https://journal-lab.vercel.app/docs)**

---

## Environment Variables

| Variable | Required | Default | Purpose |
| :--- | :---: | :--- | :--- |
| `GROQ_API_KEY` | For AI features | — | Enables Research Gaps, Lucia chat, experiment planning, Vision AI |
| `GROQ_RAG_MODEL` | No | `qwen/qwen3.8-27b` | Primary Groq model (auto-falls back to `openai/gpt-oss-20b` on `429`) |
| `GROQ_VISION_MODEL` | No | `qwen/qwen3.8-27b` | Groq Vision model for diagram explanation |
| `ELEVENLABS_API_KEY` | For Lucia voice | — | ElevenLabs key with **`text_to_speech`** permission enabled |
| `ELEVENLABS_VOICE_ID` | No | `EXAVITQu4vr4xnSDxMaL` | Voice ID (*Sarah*); customizable to any ElevenLabs voice |
| `ELEVENLABS_MODEL_ID` | No | `eleven_flash_v2_5` | Low-latency ElevenLabs TTS model |
| `OPENALEX_API_KEY` | No | — | Boosts OpenAlex free daily quota 10× (works anonymously without it) |
| `SERPER_API_KEY` / `TAVILY_API_KEY` | No | — | Upgrades Lucia's `🌐 Web` toggle to Google/Tavily search |
| `HF_TOKEN` | No | — | Enables exact live `all-MiniLM-L6-v2` query encoding via HF Router |
| `USE_LOCAL_ENCODER` | No | `0` | Set to `1` only on high-RAM machines with `requirements-ml.txt` |

---

## Local Development

```bash
git clone https://github.com/Radheya4885/Journal-Lab.git
cd Journal-Lab

# Install slim production dependencies (no PyTorch required)
pip install -r requirements.txt

# Copy env template and add optional keys
cp .env.example .env

# Run FastAPI + frontend together on http://127.0.0.1:8000
python run.py
```

### Full Offline ML / Re-Indexing Workflow
```bash
pip install -r requirements-ml.txt
python backend/build_index.py --force
python scripts/export_lite_artifacts.py   # Regenerates compact 10.39 MB Vercel artifacts
python -m pytest tests/
```

---

## Repository Structure

```text
Journal-Lab/
├── api/index.py                  # Vercel Python ASGI entrypoint
├── backend/
│   ├── main.py                   # FastAPI routes, GZip, CDN caching, TTS
│   ├── config.py                 # Env & artifact path settings
│   ├── schemas.py                # Pydantic request/response models
│   ├── retrieval.py              # Pure-NumPy LiteTfidfEngine + MiniLM RRF
│   ├── openalex_service.py       # Live OpenAlex OA client (keep-alive + TTL cache)
│   ├── web_search_service.py     # Wikipedia + DDG IA (+ optional Serper/Tavily)
│   ├── rag_service.py            # Groq RAG, per-paper gaps, Lucia chat
│   ├── figure_service.py         # Parallel HTML5/HF figure scraper + WebP
│   ├── relevance_net.py          # Offline PyTorch RelevanceFFNN definition
│   └── build_index.py            # Offline TF-IDF + MiniLM index builder
├── scripts/
│   ├── export_lite_artifacts.py  # Exports pickle-free serverless artifacts
│   └── train_relevance_net.py    # Trains RelevanceFFNN offline
├── models/                       # Compact serverless + legacy ML artifacts
├── data/                         # Dataset, experiment reports, cached figures
├── reports/                      # RelevanceFFNN eval JSON & traceability logs
├── tests/                        # API & retrieval pytest suite
├── index.html                    # Main SPA layout & modals (Gaps, Lucia, Figures)
├── styles.css                    # Glassmorphic UI, 3D book loader, responsive CSS
├── app.js                        # Client logic, caching, voice & chat controller
├── gradient-wave-bg.js           # WebGL ambient gradient wave background
├── vercel.json / .vercelignore   # Vercel Serverless config (excludeFiles)
└── Dockerfile / render.yaml      # Lightweight container config (low-RAM safe)
```

---

## Limitations & Notes

1. **Local Corpus Scope:** Local hybrid search ranks over the 4,900 papers in `data/arxiv_papers_enriched_semantic_scholar_v1.csv`; toggle **OpenAlex Live** for 250M+ cross-disciplinary open-access works.
2. **Groq Free-Tier OTPM:** LLM calls cap `max_completion_tokens` at `<= 850` to stay safely under `qwen/qwen3.8-27b`'s 1,000 OTPM free-tier cap, with automatic fallback to `openai/gpt-oss-20b`.
3. **Full-Text Grounding:** Gap extraction and Lucia rely on titles, abstracts, and metadata — verify fine-grained experimental details against the full paper PDF before claiming novelty.
4. **Optional Offline Models:** `RelevanceFFNN` (`models/relevance_net.pt`) and `SPECTER2` experiment outputs are preserved for research benchmarking and are not active in the production serverless path.
