"""FastAPI Async Gateway for chunked ingestion, task status polling, Range streaming, and Vision RAG search.

Architectural Notes:
- Non-Blocking Event Loop: Zero OpenCV frame decoding or heavy image batch inference
  runs inside FastAPI. Multi-GB uploads arrive as 5MB slices (`/upload/chunk`),
  stream-reassemble via `anyio.to_thread.run_sync`, and dispatch to Celery.
- Multimodal Search Isolation: Text query encoding (~15ms) runs inside a bounded
  `ThreadPoolExecutor`, Qdrant vector filtering uses `AsyncQdrantClient`, and
  Savitzky-Golay smoothing runs off the main event loop.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import time
import uuid
from typing import Optional

import anyio
from celery.result import AsyncResult
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from qdrant_client import AsyncQdrantClient, QdrantClient
import redis.asyncio as aioredis

from backend.app.config import Settings, get_settings
from backend.app.schemas import (
    ChunkUploadResponse,
    CompleteUploadRequest,
    CompleteUploadResponse,
    HealthResponse,
    HighlightIntervalSchema,
    SearchLatencyMetrics,
    SearchRequest,
    SearchResponse,
    TaskStatusEnum,
    TaskStatusResponse,
    TimelinePointSchema,
    VideoListResponse,
    VideoRecord,
)
from backend.app.storage import (
    delete_video_files,
    iter_file_range,
    list_video_records,
    load_video_record,
    make_new_video_record,
    parse_range_header,
    resolve_video_file_path,
    save_video_record,
    verify_and_assemble_chunks,
    write_chunk_part,
)
from backend.app.tasks import process_video_task
from backend.app.text_encoder import AsyncTextEncoderService
from backend.app.vector_store import (
    delete_video_vectors,
    ensure_qdrant_collection,
    query_video_timeline,
)
from backend.app.worker import celery_app
from ml_pipeline.smoothing import extract_highlight_intervals, smooth_similarity_curve


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize directories, async Qdrant/Redis clients, and text encoder pool."""
    settings: Settings = get_settings()
    settings.ensure_directories()

    async_qdrant = AsyncQdrantClient(url=settings.qdrant_url, timeout=30.0)
    async_redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    text_encoder = AsyncTextEncoderService(
        model_name=settings.clip_model_name,
        max_workers=settings.text_encoder_workers,
    )

    # Best-effort Qdrant collection bootstrap on startup; Celery worker also ensures it.
    try:
        sync_qdrant = QdrantClient(url=settings.qdrant_url, timeout=5.0)
        try:
            await anyio.to_thread.run_sync(
                ensure_qdrant_collection,
                sync_qdrant,
                settings.qdrant_collection,
                settings.embedding_dim,
            )
        finally:
            sync_qdrant.close()
    except Exception:
        pass

    app.state.settings = settings
    app.state.qdrant = async_qdrant
    app.state.redis = async_redis
    app.state.text_encoder = text_encoder

    try:
        yield
    finally:
        text_encoder.shutdown()
        await async_qdrant.close()
        await async_redis.aclose()


app = FastAPI(
    title="Vision RAG Video Search Engine",
    version="1.0.0",
    description="Distributed chunked video ingestion, batched CLIP indexing, and temporal heatmap search.",
    lifespan=lifespan,
)

_startup_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_startup_settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
)


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", get_settings())


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(request: Request) -> HealthResponse:
    """Verify Redis and Qdrant reachability without blocking the event loop."""
    settings = _get_settings(request)
    redis_ok = False
    qdrant_ok = False

    try:
        redis_client: aioredis.Redis = request.app.state.redis
        redis_ok = bool(await redis_client.ping())
    except Exception:
        redis_ok = False

    try:
        qdrant_client: AsyncQdrantClient = request.app.state.qdrant
        await qdrant_client.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False

    return HealthResponse(
        status="ok" if (redis_ok and qdrant_ok) else "degraded",
        redis_ok=redis_ok,
        qdrant_ok=qdrant_ok,
        collection_name=settings.qdrant_collection,
    )


@app.post("/upload/chunk", response_model=ChunkUploadResponse, tags=["Ingestion"])
async def upload_chunk(
    request: Request,
    upload_id: str = Form(...),
    chunk_index: int = Form(..., ge=0),
    total_chunks: int = Form(..., ge=1),
    chunk_sha256: Optional[str] = Form(default=None),
    chunk: UploadFile = File(...),
) -> ChunkUploadResponse:
    """Persist a single binary file slice (default 5 MiB) to staged upload storage."""
    settings = _get_settings(request)
    payload = await chunk.read()
    await chunk.close()

    if len(payload) > settings.max_chunk_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Chunk size {len(payload)} bytes exceeds ceiling "
                f"{settings.max_chunk_size_bytes} bytes."
            ),
        )

    try:
        sha256 = await anyio.to_thread.run_sync(
            write_chunk_part,
            settings.upload_dir,
            upload_id,
            chunk_index,
            total_chunks,
            payload,
            chunk_sha256,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return ChunkUploadResponse(
        upload_id=upload_id,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        bytes_received=len(payload),
        sha256=sha256,
    )


@app.post(
    "/upload/complete",
    response_model=CompleteUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Ingestion"],
)
async def complete_upload(
    request: Request,
    body: CompleteUploadRequest,
) -> CompleteUploadResponse:
    """Verify chunk integrity, stream-reassemble video on disk, and dispatch Celery ML job."""
    settings = _get_settings(request)
    video_id = f"vid_{uuid.uuid4().hex[:16]}"

    try:
        final_video_path = await anyio.to_thread.run_sync(
            verify_and_assemble_chunks,
            settings.upload_dir,
            settings.video_dir,
            body.upload_id,
            video_id,
            body.filename,
            body.total_chunks,
            body.file_size,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # Dispatch async Celery task immediately without blocking the HTTP response
    async_result = process_video_task.delay(
        video_id=video_id,
        video_path=str(final_video_path),
        sample_fps=body.sample_fps,
        batch_size=body.batch_size,
    )

    record = make_new_video_record(
        video_id=video_id,
        filename=body.filename,
        file_size=body.file_size,
        task_id=async_result.id,
        sample_fps=body.sample_fps,
    )
    await anyio.to_thread.run_sync(save_video_record, settings.video_dir, record)

    return CompleteUploadResponse(
        video_id=video_id,
        task_id=async_result.id,
        status=TaskStatusEnum.PENDING,
        filename=body.filename,
        file_size=body.file_size,
        stream_url=record.stream_url,
    )


@app.get("/tasks/{task_id}", response_model=TaskStatusResponse, tags=["Tasks"])
async def get_task_status(task_id: str) -> TaskStatusResponse:
    """Poll Celery/Redis task state and real-time indexing progress."""
    result: AsyncResult = AsyncResult(task_id, app=celery_app)
    state = result.state
    info = result.info if isinstance(result.info, dict) else {}

    if state == "PENDING":
        return TaskStatusResponse(
            task_id=task_id,
            status=TaskStatusEnum.PENDING,
            stage="Queued for ML worker",
            progress=0.0,
        )

    if state in ("STARTED", "PROGRESS"):
        return TaskStatusResponse(
            task_id=task_id,
            video_id=info.get("video_id"),
            status=TaskStatusEnum.PROCESSING,
            stage=str(info.get("stage", "Processing video")),
            progress=float(info.get("progress", 0.0)),
            frames_processed=int(info.get("frames_processed", 0)),
            total_frames=int(info.get("total_frames", 0)),
            duration_sec=float(info.get("duration_sec", 0.0)),
        )

    if state == "SUCCESS":
        payload = result.result if isinstance(result.result, dict) else {}
        return TaskStatusResponse(
            task_id=task_id,
            video_id=payload.get("video_id"),
            status=TaskStatusEnum.COMPLETED,
            stage=str(payload.get("stage", "Indexing complete")),
            progress=100.0,
            frames_processed=int(payload.get("frames_processed", 0)),
            total_frames=int(payload.get("total_frames", 0)),
            duration_sec=float(payload.get("duration_sec", 0.0)),
        )

    # FAILURE / REVOKED / RETRY
    error_message = str(result.info) if result.info else f"Task entered state {state}"
    return TaskStatusResponse(
        task_id=task_id,
        video_id=info.get("video_id"),
        status=TaskStatusEnum.FAILED,
        stage="Indexing failed",
        progress=0.0,
        error=error_message,
    )


@app.get("/videos", response_model=VideoListResponse, tags=["Videos"])
async def list_videos(request: Request) -> VideoListResponse:
    """Return all uploaded/indexed videos ordered newest-first."""
    settings = _get_settings(request)
    records = await anyio.to_thread.run_sync(list_video_records, settings.video_dir)
    return VideoListResponse(videos=records)


@app.get("/videos/{video_id}", response_model=VideoRecord, tags=["Videos"])
async def get_video(request: Request, video_id: str) -> VideoRecord:
    """Return metadata for a single video."""
    settings = _get_settings(request)
    try:
        record = await anyio.to_thread.run_sync(load_video_record, settings.video_dir, video_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    return record


@app.get("/videos/{video_id}/stream", tags=["Videos"])
async def stream_video(
    request: Request,
    video_id: str,
    range_header: Optional[str] = Header(default=None, alias="Range"),
) -> StreamingResponse:
    """Serve video bytes with full HTTP 206 Range support for instant HTML5 seeking."""
    settings = _get_settings(request)
    try:
        video_path = await anyio.to_thread.run_sync(
            resolve_video_file_path, settings.video_dir, video_id
        )
        record = await anyio.to_thread.run_sync(load_video_record, settings.video_dir, video_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if video_path is None or not video_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video file not found")

    file_size = video_path.stat().st_size
    content_type = record.content_type if record else "video/mp4"

    try:
        byte_range = parse_range_header(range_header, file_size)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            detail=str(exc),
            headers={"Content-Range": f"bytes */{file_size}"},
        ) from exc

    if byte_range is None:
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
        }
        return StreamingResponse(
            iter_file_range(video_path, 0, max(0, file_size - 1)),
            status_code=status.HTTP_200_OK,
            media_type=content_type,
            headers=headers,
        )

    start, end = byte_range
    content_length = (end - start) + 1
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(
        iter_file_range(video_path, start, end),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type=content_type,
        headers=headers,
    )


@app.delete("/videos/{video_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Videos"])
async def delete_video(request: Request, video_id: str) -> None:
    """Delete video binary, metadata sidecar, and Qdrant frame vectors."""
    settings = _get_settings(request)
    try:
        removed = await anyio.to_thread.run_sync(delete_video_files, settings.video_dir, video_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    qdrant_client: AsyncQdrantClient = request.app.state.qdrant
    try:
        await delete_video_vectors(qdrant_client, settings.qdrant_collection, video_id)
    except Exception:
        pass

    if not removed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")


@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search_video(request: Request, body: SearchRequest) -> SearchResponse:
    """Embed text query, filter Qdrant by video_id, smooth timeline, and extract highlights."""
    t_total_start = time.perf_counter()
    settings = _get_settings(request)

    try:
        record = await anyio.to_thread.run_sync(load_video_record, settings.video_dir, body.video_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")

    text_encoder: AsyncTextEncoderService = request.app.state.text_encoder
    qdrant_client: AsyncQdrantClient = request.app.state.qdrant

    # 1. Encode query off the asyncio event loop
    t_enc_start = time.perf_counter()
    query_vector = await text_encoder.encode_query(body.query)
    text_encode_ms = (time.perf_counter() - t_enc_start) * 1000.0

    # 2. Filtered vector search across the entire video's timeline
    t_qdrant_start = time.perf_counter()
    scored_points = await query_video_timeline(
        client=qdrant_client,
        collection_name=settings.qdrant_collection,
        video_id=body.video_id,
        query_vector=query_vector,
    )
    vector_query_ms = (time.perf_counter() - t_qdrant_start) * 1000.0

    if not scored_points:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No indexed frame embeddings found for this video yet.",
        )

    # 3. Temporal smoothing + highlight interval extraction off the event loop
    t_smooth_start = time.perf_counter()
    timestamps = [p.timestamp for p in scored_points]
    raw_scores = [p.score for p in scored_points]

    smoothed = await anyio.to_thread.run_sync(
        smooth_similarity_curve,
        raw_scores,
        body.smoothing_window,
        2,
        body.smoothing_method,
    )
    highlights = await anyio.to_thread.run_sync(
        extract_highlight_intervals,
        timestamps,
        raw_scores,
        smoothed,
        body.threshold,
        body.top_k,
        body.merge_gap_sec,
        1.0,
    )
    smoothing_ms = (time.perf_counter() - t_smooth_start) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    timeline = [
        TimelinePointSchema(
            timestamp=round(pt.timestamp, 3),
            frame_index=pt.frame_index,
            raw_score=round(pt.score, 5),
            smoothed_score=round(float(smooth_val), 5),
        )
        for pt, smooth_val in zip(scored_points, smoothed)
    ]

    duration_sec = record.duration_sec if record.duration_sec > 0 else float(timestamps[-1])

    return SearchResponse(
        video_id=body.video_id,
        query=body.query,
        duration_sec=round(duration_sec, 3),
        total_points=len(timeline),
        timeline=timeline,
        highlights=[
            HighlightIntervalSchema(
                start_time=h.start_time,
                end_time=h.end_time,
                peak_time=h.peak_time,
                peak_score=h.peak_score,
                mean_score=h.mean_score,
            )
            for h in highlights
        ],
        latency=SearchLatencyMetrics(
            text_encode_ms=round(text_encode_ms, 2),
            vector_query_ms=round(vector_query_ms, 2),
            smoothing_ms=round(smoothing_ms, 2),
            total_ms=round(total_ms, 2),
        ),
    )
