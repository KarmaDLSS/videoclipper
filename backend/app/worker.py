"""Celery application and persistent worker-process ML model initialization.

Architectural Notes:
- `worker_prefetch_multiplier=1` and `task_acks_late=True` prevent a worker from
  hoarding multiple multi-GB video indexing jobs in its local queue, ensuring fair
  load distribution and crash recovery if a container is OOM-killed.
- `CLIPModel` (~600MB) is loaded ONCE at `@worker_process_init` into process-local
  memory and reused across every micro-batch of every video indexing job.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

from celery import Celery
from celery.signals import worker_process_init
from qdrant_client import QdrantClient

from backend.app.config import get_settings
from backend.app.vector_store import ensure_qdrant_collection
from ml_pipeline.embedder import CLIPEmbedder

logger = logging.getLogger(__name__)
settings = get_settings()

celery_app = Celery(
    "vision_rag_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    result_expires=86_400,
    broker_connection_retry_on_startup=True,
)

_init_lock = threading.Lock()
_worker_embedder: Optional[CLIPEmbedder] = None
_worker_qdrant: Optional[QdrantClient] = None


def get_worker_embedder() -> CLIPEmbedder:
    """Return persistent process-local CLIPEmbedder (initializing once if needed)."""
    global _worker_embedder
    if _worker_embedder is None:
        with _init_lock:
            if _worker_embedder is None:
                logger.info("Loading CLIP model '%s' into worker memory...", settings.clip_model_name)
                _worker_embedder = CLIPEmbedder(model_name=settings.clip_model_name)
                logger.info(
                    "CLIP model loaded on device='%s' (dim=%d)",
                    _worker_embedder.device,
                    _worker_embedder.embedding_dim,
                )
    return _worker_embedder


def get_worker_qdrant() -> QdrantClient:
    """Return persistent process-local QdrantClient and verify collection index."""
    global _worker_qdrant
    if _worker_qdrant is None:
        with _init_lock:
            if _worker_qdrant is None:
                client = QdrantClient(url=settings.qdrant_url, timeout=30.0)
                ensure_qdrant_collection(
                    client=client,
                    collection_name=settings.qdrant_collection,
                    embedding_dim=settings.embedding_dim,
                )
                _worker_qdrant = client
    return _worker_qdrant


@worker_process_init.connect
def on_worker_process_init(**_: object) -> None:
    """Preload CLIP weights and Qdrant client immediately on Celery worker boot."""
    get_worker_embedder()
    try:
        get_worker_qdrant()
    except Exception as exc:
        logger.warning("Qdrant warmup skipped on boot (will retry on task): %s", exc)
