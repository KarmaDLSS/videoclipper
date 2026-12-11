"""Strict Pydantic v2 API contracts shared across FastAPI and documented for TypeScript."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class TaskStatusEnum(str, Enum):
    """Lifecycle states of an asynchronous video indexing job."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class VideoStatusEnum(str, Enum):
    """Lifecycle states of an uploaded video asset."""

    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class ChunkUploadResponse(BaseModel):
    """Response returned after persisting a single binary upload chunk."""

    upload_id: str
    chunk_index: int
    total_chunks: int
    bytes_received: int
    sha256: str


class CompleteUploadRequest(BaseModel):
    """Request payload finalizing a multi-chunk video upload."""

    upload_id: str = Field(..., min_length=8, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    filename: str = Field(..., min_length=1, max_length=255)
    total_chunks: int = Field(..., ge=1, le=20_000)
    file_size: int = Field(..., ge=1)
    sample_fps: float = Field(default=1.0, gt=0.0, le=30.0)
    batch_size: int = Field(default=32, ge=1, le=128)


class CompleteUploadResponse(BaseModel):
    """Immediate non-blocking response after chunk reassembly and Celery dispatch."""

    video_id: str
    task_id: str
    status: TaskStatusEnum
    filename: str
    file_size: int
    stream_url: str


class TaskStatusResponse(BaseModel):
    """Real-time job progress polled from Celery/Redis."""

    task_id: str
    video_id: Optional[str] = None
    status: TaskStatusEnum
    stage: str
    progress: float = Field(..., ge=0.0, le=100.0)
    frames_processed: int = Field(default=0, ge=0)
    total_frames: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    error: Optional[str] = None


class VideoRecord(BaseModel):
    """Persisted metadata record for an uploaded video."""

    video_id: str
    filename: str
    file_size: int
    content_type: str
    status: VideoStatusEnum
    task_id: Optional[str] = None
    duration_sec: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    indexed_frames: int = 0
    sample_fps: float = 1.0
    created_at: datetime
    updated_at: datetime
    stream_url: str
    error: Optional[str] = None


class VideoListResponse(BaseModel):
    """List of videos registered in the system."""

    videos: List[VideoRecord]


class SearchRequest(BaseModel):
    """Natural language semantic query against an indexed video."""

    video_id: str = Field(..., min_length=4, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    query: str = Field(..., min_length=1, max_length=300)
    smoothing_method: Literal["savgol", "moving_avg"] = "savgol"
    smoothing_window: int = Field(default=5, ge=1, le=31)
    top_k: int = Field(default=6, ge=1, le=25)
    threshold: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    merge_gap_sec: float = Field(default=3.0, ge=0.0, le=30.0)


class TimelinePointSchema(BaseModel):
    """Single temporal similarity point mapped to video time."""

    timestamp: float
    frame_index: int
    raw_score: float
    smoothed_score: float


class HighlightIntervalSchema(BaseModel):
    """Detected contiguous semantic highlight cluster."""

    start_time: float
    end_time: float
    peak_time: float
    peak_score: float
    mean_score: float


class SearchLatencyMetrics(BaseModel):
    """Per-stage search latency breakdown in milliseconds."""

    text_encode_ms: float
    vector_query_ms: float
    smoothing_ms: float
    total_ms: float


class SearchResponse(BaseModel):
    """Full multimodal search response powering the interactive Canvas heatmap."""

    video_id: str
    query: str
    duration_sec: float
    total_points: int
    timeline: List[TimelinePointSchema]
    highlights: List[HighlightIntervalSchema]
    latency: SearchLatencyMetrics


class HealthResponse(BaseModel):
    """Infrastructure health check status."""

    status: Literal["ok", "degraded"]
    redis_ok: bool
    qdrant_ok: bool
    collection_name: str
