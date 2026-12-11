# Automated Video Highlight Generator & Multimodal Search Engine (Vision RAG)

A production-oriented, full-stack **Vision RAG** platform for ingesting multi-GB videos, extracting temporal visual embeddings with **CLIP (`openai/clip-vit-base-patch32`)**, indexing them into **Qdrant**, and searching scenes via natural language with an interactive **HTML5 Canvas temporal similarity heatmap**.

---

## System Architecture

```mermaid
flowchart LR
    UI["React + TypeScript Client<br/>5 MiB Blob.slice() Pool (3x)"] -->|POST /upload/chunk| API["FastAPI Async Gateway"]
    UI -->|POST /upload/complete| API
    API -->|8 MiB Buffered Reassembly| Disk["Local / Shared Video Storage"]
    API -->|Enqueue Task + Return task_id| Redis["Redis (Broker + Result Backend)"]
    Redis -->|worker_prefetch=1| Worker["Celery ML Worker<br/>Persistent CLIPModel + OpenCV"]
    Disk -->|Streaming cap.grab / micro-batch 32| Worker
    Worker -->|Batched L2-Normalized Upsert| Qdrant["Qdrant Vector DB<br/>512-d Cosine + video_id Index"]
    Worker -->|Progress Events| Redis
    UI -->|GET /tasks/{task_id}| API
    UI -->|POST /search| API
    API -->|ThreadPool Text Encode| API
    API -->|Filtered Timeline Query| Qdrant
    API -->|Savitzky-Golay Smoothing| UI
    UI <-->|HTTP 206 Range Stream| API
```

---

## Repository Structure

```text
/videoclipper
├── /frontend            # React + TypeScript + Vite (Chunked Uploader, Video Player, Canvas Heatmap)
├── /backend             # FastAPI Async Gateway, Pydantic v2 Schemas, Celery Worker, Qdrant Client
├── /ml_pipeline         # Streaming OpenCV Extractor, Batched CLIP Embedder, Temporal Smoothing, Sandbox
├── /tests               # Unit & integration tests for ML pipeline, chunked ingestion, Range streaming, and search
├── docker-compose.yml   # Redis (broker/backend) + Qdrant (persistent vector database)
├── .gitignore           # Excludes *.mp4, *.mov, extracted_frames/, venv/, node_modules/, *.pt, *.bin
└── README.md
```

---

## Engineering Bottleneck Analysis & Design Trade-offs

1. **Event-Loop & GIL Isolation (FastAPI vs. ML Compute)**
   - **Bottleneck:** Running OpenCV decoding or batched CLIP inference inside FastAPI `async def` handlers blocks Python's single-threaded `asyncio` loop, stalling health checks, chunk uploads, and status polls.
   - **Solution:** Heavy video decoding and frame embedding are completely decoupled into **Celery** workers (`worker_prefetch_multiplier=1`, `task_acks_late=True`). Query text encoding (~15 ms for a single 77-token string) runs inside a bounded `ThreadPoolExecutor` (`backend/app/text_encoder.py`), while Qdrant calls use `AsyncQdrantClient`.

2. **Multi-GB Upload Resilience & O(1) Memory Reassembly**
   - **Bottleneck:** Single-request multipart uploads fail on reverse-proxy timeouts and spike RAM.
   - **Solution:** The TypeScript client slices files via `Blob.slice()` into **5 MiB chunks** with SHA-256 verification, a **3-worker concurrency pool**, and exponential backoff retries (`frontend/src/api/client.ts`). FastAPI writes each part atomically (`os.replace()`) and reassembles `/upload/complete` using an **8 MiB streaming copy buffer** (`shutil.copyfileobj`), keeping memory `O(1)`.

3. **GPU Memory Exhaustion vs. Kernel Underutilization (Micro-Batching)**
   - **Bottleneck:** Loading all video frames into RAM/VRAM triggers OOM crashes; scoring 1 frame at a time underutilizes GPU tensor cores.
   - **Solution:** `ml_pipeline/extractor.py` streams frames using `cap.grab()` on skipped frames (avoiding unnecessary YUV-to-BGR conversions) and yields bounded micro-batches (`batch_size=32`, shape `[32, 3, 224, 224]`) into `CLIPEmbedder.encode_images` under `torch.inference_mode()`. `CLIPModel` is loaded **once** per worker via `@worker_process_init.connect`.

4. **Noisy Frame Similarity & Temporal Smoothing**
   - **Bottleneck:** Frame-level CLIP cosine similarity exhibits sharp single-frame dropouts during motion blur or camera cuts, fragmenting search heatmaps.
   - **Solution:** `ml_pipeline/smoothing.py` applies a **Savitzky-Golay filter** (`scipy.signal.savgol_filter`) to suppress high-frequency jitter while preserving peak amplitudes, then clusters contiguous regions into highlight intervals (`start_time`, `end_time`, `peak_time`, `peak_score`).

5. **Instant Seeking on Multi-GB Videos**
   - **Solution:** `GET /videos/{video_id}/stream` implements full **HTTP `206 Partial Content` Range** streaming in 1 MiB async chunks so HTML5 `<video>` scrubbing jumps to any timestamp immediately.

---

## Local Setup & Running Guide

### 1. Start Infrastructure (Redis + Qdrant)
```bash
docker compose up -d
```

### 2. Python Environment & Phase 1 ML Sandbox
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r backend/requirements.txt

# Phase 1 standalone sandbox verification (auto-generates a synthetic test video with --demo)
python -m ml_pipeline.sandbox --demo --query "bright red rectangle" --query "blue circle"
```

### 3. Start Celery ML Worker & FastAPI Gateway
Run from the repository root in two terminals:

```bash
# Terminal 1: Celery Worker (use --pool=solo on Windows)
celery -A backend.app.worker.celery_app worker --loglevel=info --pool=solo

# Terminal 2: FastAPI Async Gateway
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Start TypeScript Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/upload`, `/tasks`, `/videos`, `/search`, and `/health` to `http://localhost:8000`.

---

## Core API Contract

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/upload/chunk` | Persist a 5 MiB binary chunk with optional SHA-256 verification |
| `POST` | `/upload/complete` | Stream-reassemble video on disk & dispatch Celery indexing task (`202 Accepted`) |
| `GET` | `/tasks/{task_id}` | Poll Celery/Redis job stage & percentage progress |
| `GET` | `/videos` | List uploaded videos and indexing metadata |
| `GET` | `/videos/{video_id}/stream` | Serve video with HTTP `206 Partial Content` Range support |
| `POST` | `/search` | Encode natural language query, filter Qdrant by `video_id`, smooth & return highlights |
| `DELETE` | `/videos/{video_id}` | Delete video binary, metadata sidecar, and Qdrant vectors |
| `GET` | `/health` | Check Redis and Qdrant connectivity |
