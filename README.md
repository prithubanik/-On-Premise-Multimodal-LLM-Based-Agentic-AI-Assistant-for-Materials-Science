# On-Premise Multimodal LLM-Based Agentic AI Assistant for Materials Science

> **Status:** Active development — full repository release scheduled for **December 20**.

An on-premise multimodal Retrieval-Augmented Generation (RAG) and agentic research assistant built for materials science workflows at the **Institute for Materials Research (IMFAA), Aalen University**.

Materials research groups accumulate decades of heterogeneous data: German and English theses, technical reports, scientific papers, and microscopy archives (SEM, light microscopy, Kerr microscopy, `.tif`/`.czi` captures). Standard cloud LLMs cannot be used on unpublished institutional data, and naive chunk-based RAG breaks down when tables, figures, and multi-page experimental setups are split apart.

This system runs locally over Docker and Ollama (`gemma4:31b` + `qwen3-embedding:8b`) with isolated Qdrant vector vaults for documents and microscopy images, a page-linked temporal graph schema, and LangGraph agents that cross-check internal vault records against external academic APIs.

---

## Core Capabilities

- **100% On-Premise Core Stack:** Local inference and embeddings via Ollama on NVIDIA GPUs; no internal PDFs or micrographs leave the workstation.
- **Dual-Lane Multimodal PDF Ingestion:** Automatically routes text-dense pages through a fast text + figure-captioning lane and scanned/diagram-heavy pages through full vision-LLM parsing with agentic bounding-box cropping.
- **Page-Level Temporal Graph:** Stores full-page multimodal payloads in Qdrant linked via deterministic MD5-based UUIDs (`previous_node_id` / `next_node_id`), preserving narrative flow across page boundaries.
- **Isolated Microscopy Vision Vault:** Indexes `.png`, `.jpg`, `.tif`/`.tiff`, and Zeiss `.czi` micrographs into a dedicated Qdrant instance (`imfaa_vision_vault`) for image-to-image similarity matching, text-to-image retrieval, and defect bounding-box detection.
- **Multi-Route Agentic Orchestration:** LangGraph state machines handle query decomposition, parallel retrieval (local text vault, local vision vault, Elsevier Scopus, Semantic Scholar), and a self-checking citation/hallucination critic loop (up to 5 iterations).
- **Local RAGAS Evaluation Pipeline:** Logs query-context-answer traces by engine and evaluates `faithfulness` and `answer_relevancy` offline using local judge models.

---

## System Architecture

The stack is orchestrated via `docker-compose.yml` across five core containers (plus an optional TCP bridge for local network forwarding).

```mermaid
flowchart TB
    subgraph UI["Frontend & Access Layer"]
        ST["Streamlit Portal\nmain.py · :8080 -> 8501"]
        VS["Standalone Vision UI\nvision_app.py · :8902 -> 8502"]
        BR["Optional TCP Bridge\nbridge.py · :8905"]
    end

    subgraph Agents["Retrieval & Agentic Layer"]
        RT["TemporalRetriever\nretrieval_engine.py"]
        MA["Multimodal Agent\nmultimodal_agent.py (LangGraph)"]
        AA["Academic Agent\nacademic_agent.py (LangGraph)"]
        SM["Document Summarizer\nsummarizer.py"]
        VP["Vision Pipeline\nvision.py"]
    end

    subgraph Ingest["Background Ingestion"]
        WT["Folder Watcher\nwatcher.py (30s poll)"]
        PE["PyMuPDF Extractor\npdf_extractor.py"]
        TL["Dual-Lane Processor\ntemporal_loop.py"]
    end

    subgraph Storage["Vector Storage & Inference"]
        OL["Ollama Server (NVIDIA GPU)\ngemma4:31b · qwen3-embedding:8b\n:8900 -> 11434"]
        QD["Qdrant Text Vault\nimfaa_research_vault (4096-d)\n:6333 / :6334"]
        QV["Qdrant Vision Vault\nimfaa_vision_vault (4096-d)\n:6335 / :6336"]
    end

    subgraph External["Optional External APIs"]
        EL["Elsevier / Scopus API"]
        SS["Semantic Scholar API"]
    end

    BR --> ST
    ST --> RT & MA & AA & SM & VP
    VS --> VP

    WT --> PE --> TL
    TL --> OL
    TL --> QD

    RT --> QD & OL
    SM --> QD & OL
    VP --> QV & OL
    MA --> QD & QV & OL & EL & SS
    AA --> RT & OL & EL & SS
```

### Container Breakdown

| Service | Container Name | Host Port | Role |
| :--- | :--- | :--- | :--- |
| `ollama` | `ollama` | `8900` | GPU-accelerated model server hosting `gemma4:31b` and `qwen3-embedding:8b` |
| `qdrant` | `qdrant_db` | `6333` / `6334` | Vector store for `imfaa_research_vault` (4096-dim, Cosine, mmap payload) |
| `qdrant_vision` | `qdrant_vision_db` | `6335` / `6336` | Isolated vector store for `imfaa_vision_vault` (microscopy images) |
| `app` | `gemma_chatbot` | `8080` | Main Streamlit research portal (`main.py`) with auth, upload, chat, and vision controls |
| `vision_search` | `gemma_vision_search` | `8902` | Dedicated microscopy search interface (`vision_app.py`) |
| `document_ingestor` | `gemma_ingestor_worker` | — | Background worker (`watcher.py`) ingesting PDFs from `professor_docs/` and `shared_docs/` |

---

## Multimodal Embedding & Ingestion Pipeline

Standard fixed-size text chunking frequently detaches captions from micrographs, splits experimental tables in half, and loses cross-page context. Instead of arbitrary token windows, this pipeline treats each **page** as a structured multimodal node.

```mermaid
flowchart TD
    A["New PDF in professor_docs/ or shared_docs/"] --> B["watcher.py\nChecks Qdrant for existing document_id"]
    B -->|Already Indexed| Z["Move to _processed/"]
    B -->|New Document| C["PDFExtractor (PyMuPDF generator)\n1. Extract raw text\n2. Render full page at 150 DPI JPEG\n3. Extract raster images > 15 KB"]

    C --> D{"Word Count > 50?"}

    D -->|"Yes: Hybrid Fast Lane"| E["Keep native PyMuPDF text"]
    E --> F["For each extracted raster image:\nCaption via gemma4:31b using\nsurrounding page text ([:1500] chars)"]
    F --> G["Assemble content_sequence\n& append [FIGURE DESCRIPTION] to full_context"]

    D -->|"No: Vision Lane\n(Scans / Heavy Diagrams)"| H["Send full-page render + crops to\ngemma4:31b (JSON mode)"]
    H --> I["Parse ordered text, tables, figures\n+ normalized [0-1000] box_2d coords"]
    I --> J["Agentic Cropping\nCrop missed figures via PIL / PyMuPDF"]
    J --> G

    G --> K["VRAM Safeguard\nUnload gemma4:31b (keep_alive=0)\nSleep 2s"]
    K --> L["Generate 4096-d Vector\nqwen3-embedding:8b\n(num_ctx=8192, max 32k chars)"]
    L --> M["Deterministic Page UUID\nmd5(document_id + '_page_' + page_number)\nSet previous_node_id & next_node_id"]
    M --> N["Upsert PointStruct to\nimfaa_research_vault (Qdrant)"]
    N --> Z
```

### Key Engineering Decisions

1. **Deterministic Temporal Linking (`database_schema.py`):**
   Every page UUID is computed deterministically via `md5(f"{document_id}_page_{page_number}")`. Because page $N+1$'s UUID is known before page $N+1$ is processed, page $N$ can immediately store both `previous_node_id` and `next_node_id` in its payload. During retrieval, `TemporalRetriever` fetches adjacent pages in $O(1)$ ID lookups without extra vector searches.
2. **Explicit VRAM Hand-Off (`temporal_loop.py` & `retrieval_engine.py`):**
   Running a 31B VLM (`gemma4:31b`) and an 8B embedding model (`qwen3-embedding:8b`) concurrently can trigger out-of-memory errors on single-GPU workstations. Before calling the embedding endpoint, the pipeline explicitly evicts the vision model (`keep_alive=0`) and waits `1.5s–2s` before computing embeddings.
3. **Structured Page Payload (`IMFAAPayload`):**
   Validated via Pydantic, each Qdrant point stores:
   - `content_sequence`: ordered list of `ContentBlock` objects (`text`, `table`, `figure` + local `image_path`).
   - `full_context`: concatenated page text + VLM-generated figure descriptions used as the embedding input.
   - `metadata`: materials mentioned and experimental setup tags.
   - `temporal_links`: doubly-linked pointers to adjacent page UUIDs.
4. **Memory-Safe Streaming Extraction (`pdf_extractor.py`):**
   `PDFExtractor.process_document` yields `ExtractedPage` objects via a Python generator rather than holding all rendered pages of a 200-page thesis in RAM at once. Raster images smaller than `15 KB` are filtered out to avoid indexing headers, logos, and formatting artifacts.

---

## Microscopy Vision Pipeline

Microscopy data is stored separately from PDFs in `qdrant_vision` (`imfaa_vision_vault`) so visual similarity searches do not compete with text-heavy thesis chunks.

- **Format Support:** Handles `.png`, `.jpg`, `.jpeg`, `.tif`/`.tiff`, and Zeiss `.czi` microscopy files (`tifffile`, `aicspylibczi`, `imagecodecs`, `opencv-python`), converting raw captures into browser-renderable PNGs for the UI.
- **Semantic Vision Indexing (`vision.py`):** On ingestion (triggered via the sidebar **Sync Vision Pipeline** button or standalone vision app), `gemma4:31b` extracts structured metadata (`modality`, `material`, `defects`, `description`). That technical description is embedded via `qwen3-embedding:8b` and upserted to `imfaa_vision_vault`.
- **Supported Vision Operations:**
  - **Image-to-Image Similarity:** Extracts metadata from an uploaded micrograph, constructs a modality + material + microstructure query, and returns the top-5 closest matches with cosine similarity percentages.
  - **Text-to-Image Search:** Natural language queries (e.g., *"find images of..."*, *"show me images of..."*) search directly against the indexed visual descriptions.
  - **Defect / Feature Localization:** Runs `extract_defect_coordinates` on an uploaded micrograph and draws labeled bounding boxes with OpenCV (`draw_bounding_boxes`).

---

## Query Routing & Agentic Workflows

Every user prompt in `main.py` is routed according to attached media, intent keywords, and the selected reasoning depth (`Fast Insight`, `Auto-Route`, `Deep Research`).

```mermaid
flowchart TD
    Q["User Prompt (+ Optional Micrograph)"] --> R1{"Image Attached?"}

    R1 -->|Yes| I1{"Intent Keywords?"}
    I1 -->|"similar / match / compare"| V1["Semantic Vision Match\nVLM metadata -> imfaa_vision_vault (Top 5)"]
    I1 -->|"detect / find defects / locate"| V2["Object / Defect Detection\nBounding boxes drawn via OpenCV"]
    I1 -->|"General Research Question"| MA["Multimodal LangGraph Agent\n(multimodal_agent.py)"]

    R1 -->|No| R2{"Text-to-Image Trigger?\n('images of', 'picture of')"}
    R2 -->|Yes| V3["Text-to-Vision Search\nvision.search_vision_by_text"]

    R2 -->|No| R3{"Summary Trigger?\n('summarize', 'summary of')"}
    R3 -->|Yes| S1["Dense Vector RAG Summarizer\nsummarizer.py"]

    R3 -->|No| R4{"Reasoning Mode?"}
    R4 -->|"Fast Insight"| F1["Direct Local LLM Chat\ngemma4:31b (no external APIs)"]
    R4 -->|"Auto-Route / Deep Research"| AA["Academic LangGraph Agent\n(academic_agent.py)"]
```

### 1. Precision & Temporal Document Retrieval (`retrieval_engine.py`)
- **Regex Page-Locking:** Queries referencing a specific page (e.g., `page 14`, `p. 4`, `pg 22`) automatically attach a Qdrant `page_number` filter and disable adjacent-page expansion so the model only answers from that exact page.
- **Temporal Context Expansion:** For open queries, the retriever fetches the top-$k$ hits (`Fast Insight`: 2, `Auto-Route`: 4, `Deep Research`: 5), pulls `previous_node_id` and `next_node_id` for the primary hit, and harvests up to 3 linked figure images to pass directly as base64 visual inputs to `gemma4:31b`.
- **Negative Grounding & Bibliography Filtering:** Prompts instruct the model to ignore reference/bibliography pages and explicitly report when a material or hardware setup is absent from the vault. If the model returns a "no information" response, harvested UI images are suppressed.

### 2. Self-Checking Multimodal Agent (`multimodal_agent.py`)
When a user uploads a micrograph with an open-ended analytical question, the LangGraph state machine executes a fan-out / fan-in workflow with an automated verification gate:

```mermaid
flowchart LR
    AN["1. Analyze\nVLM metadata +\nBoolean/semantic query routing"] --> LT["2a. Local Text Vault\nimfaa_research_vault"]
    AN --> LV["2b. Local Vision Vault\nimfaa_vision_vault"]
    AN --> EX["2c. External APIs\nElsevier + Semantic Scholar"]

    LT & LV & EX --> SY["3. Synthesize\nStrict in-line citations\n(Doc ID / Author, Year, DOI)"]
    SY --> VA["4. Validate Gate\nChecks grounding &\ncitation compliance"]

    VA -->|is_valid = true| END1(["Return Final Answer\n+ Log to RAGAS"])
    VA -->|"is_valid = false\n(loop < 5)"| SY
    VA -->|"loop >= 5"| FB["5. Fallback Terminate\nReport discrepancy"]
```

### 3. Academic Literature Agent (`academic_agent.py`)
For text-only research queries in `Auto-Route` or `Deep Research` mode, a parallel LangGraph workflow:
1. Classifies whether the query requires external literature and extracts 2–4 search terms.
2. Fans out in parallel to `TemporalRetriever` (internal vault) and external APIs (Elsevier Scopus + Semantic Scholar).
3. Synthesizes a single Markdown report with in-line `[Author, Year]` / `[Doc ID]` citations, flags conflicts between internal lab findings and published literature, and appends a structured **References** section with DOIs.

---

## RAGAS Evaluation Framework

All runs from `TemporalRetriever` and `multimodal_agent.py` can be logged via `rag_logger.py` into `ragas_eval_log.json` (JSONL format storing `question`, `contexts`, `answer`, and `engine`).

Run offline evaluation with:

```bash
python evaluate_rag.py
```

- Uses local `gemma4:31b` (`ChatOllama`) and `qwen3-embedding:8b` (`OllamaEmbeddings`) as the RAGAS judge—no OpenAI API key required.
- Computes **`faithfulness`** and **`answer_relevancy`**, groups mean scores by retrieval engine (e.g., `TemporalRetriever_Auto-Route` vs. `LangGraph_Heavy_Agent`), and writes the full per-query breakdown to `imfaa_ragas_report.csv`.

---

## Repository Structure

```text
.
├── main.py                  # Streamlit portal, auth, sidebar vault controls, query router
├── database_schema.py       # Pydantic schemas (IMFAAPayload), MD5 UUIDs, QdrantManager
├── pdf_extractor.py         # PyMuPDF streaming page/text/raster extractor & 300-DPI cropper
├── temporal_loop.py         # Dual-lane (Fast vs. Vision) ingestion & VRAM-safe embedding
├── watcher.py               # Background daemon polling document directories every 30s
├── retrieval_engine.py      # TemporalRetriever with page-locking & multimodal figure harvesting
├── vision.py                # Microscopy ingestion (.tif/.czi/png), metadata VLM, search & detection
├── multimodal_agent.py      # LangGraph cross-vault agent with 5-iteration citation critic loop
├── academic_agent.py        # LangGraph local + Elsevier/Semantic Scholar synthesis agent
├── summarizer.py            # Dense vector RAG & linked-list full-document summarizer
├── rag_logger.py            # JSONL logger for RAGAS evaluation traces
├── evaluate_rag.py          # Offline RAGAS benchmark runner using local Ollama judge
├── bridge.py                # Optional TCP socket forwarder (:8905 -> gemma_chatbot:8501)
├── Dockerfile               # Python 3.10-slim image with Tesseract (eng/deu), Poppler, OpenCV deps
├── docker-compose.yml       # Full 6-service orchestration (Ollama, Qdrant x2, UI x2, Worker)
├── requirements.txt         # Python dependencies
├── .env.example             # Template for API keys and environment overrides
├── documents/
│   ├── professor_docs/      # Drop folder for restricted/faculty PDFs (auto-archives to _processed/)
│   └── shared_docs/         # Drop folder for shared/uploaded PDFs (auto-archives to _processed/)
├── data/
│   └── vision_images/       # Raw microscopy image directory synced to imfaa_vision_vault
└── Logo/                    # Institutional UI branding assets (optional)
```

---

## Setup & Deployment

### Prerequisites

- **OS:** Linux or Windows with WSL2
- **Docker:** Docker Engine + Docker Compose v2
- **GPU:** NVIDIA GPU with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed (recommended **>= 24 GB VRAM** for `gemma4:31b` quantization + `qwen3-embedding:8b` sequential loading)

### 1. Clone & Configure Environment

```bash
git clone [https://github.com/](https://github.com/)<your-username>/On-Premise-Multimodal-LLM-Based-Agentic-AI-Assistant-for-Materials-Science.git
cd On-Premise-Multimodal-LLM-Based-Agentic-AI-Assistant-for-Materials-Science
cp .env.example .env
```

Edit `.env` (optional—external academic APIs are only needed if you want Scopus/Semantic Scholar cross-checking):

```env
OLLAMA_HOST=http://ollama:11434
MODEL=gemma4:31b
TEXT_EMBEDDING_MODEL=qwen3-embedding:8b

QDRANT_HOST=qdrant
QDRANT_PORT=6333
VISION_QDRANT_HOST=qdrant_vision
VISION_QDRANT_PORT=6333

# Optional external academic search keys
ELSEVIER_API_KEY=your_elsevier_key_here
SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_key_here
```

Ensure volume mounts in `docker-compose.yml` use relative paths (`./data/vision_images:/app/data/vision_images` and `./Logo:/app/Logo`) rather than machine-specific host paths.

### 2. Build & Start the Stack

```bash
docker compose up -d --build
```

### 3. Pull Local Models into Ollama

Once the `ollama` container is healthy, pull the generative VLM and embedding model:

```bash
docker exec -it ollama ollama pull gemma4:31b
docker exec -it ollama ollama pull qwen3-embedding:8b
```

### 4. Access the Interfaces

- **Main Research Assistant UI:** `http://localhost:8080`
- **Standalone Vision Search UI:** `http://localhost:8902`
- **Qdrant Text Vault Dashboard:** `http://localhost:6333/dashboard`
- **Qdrant Vision Vault Dashboard:** `http://localhost:6335/dashboard`

Register an account on the login screen (stored locally in `users.json`), then upload PDFs directly through the sidebar or drop them into `documents/shared_docs/` or `documents/professor_docs/` for automatic background ingestion.

---

## Known Limitations & Roadmap (Pre-Release)

- [ ] **Authentication Hardening:** Current local login uses plaintext `users.json` intended strictly for isolated lab networks; migrating to hashed credentials + role-scoped Qdrant payload filtering (professor vs. student clearance).
- [ ] **Qdrant Client API Alignment:** Updating `client.search()` in `multimodal_agent.py` to `client.query_points()` to match newer `qdrant-client` releases used in `retrieval_engine.py`.
- [ ] **Deduplicated Summary Routing:** Consolidating the two summary routes in `main.py` into a unified dense-RAG + linked-list document reconstruction entry point.
- [ ] **Hybrid Sparse + Dense Search:** Re-introducing BM25 / SPLADE sparse vectors alongside 4096-d dense vectors in Qdrant to improve exact alloy designation recall (e.g., `100Cr6`, `Si3N4`, `Fe75.2-Nd18.8-B6`).
- [ ] **Domain VLM Fine-Tuning:** Preparing LoRA/QLoRA fine-tuning pipeline (`qLora.py`) for domain-specific microstructure and wire-counting datasets.

---

## License

Developed at the Institute for Materials Research (IMFAA), Aalen University. License details will be finalized with the December 20 public release.
