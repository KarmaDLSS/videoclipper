"""Dedicated bounded thread-pool wrapper for CLIP text query encoding.

Architectural Notes:
- Rule 1 Compliance (GIL & Event-Loop Isolation): PyTorch forward passes hold CPU
  compute / Python C-extensions for ~10-40ms even for a single 77-token query.
  Calling `CLIPEmbedder.encode_text` directly inside an `async def` FastAPI route
  would stall the single-threaded asyncio event loop for all concurrent requests
  (health checks, chunk uploads, task status polls).
- By offloading `encode_text` onto a dedicated `ThreadPoolExecutor(max_workers=2)`
  and caching the `CLIPEmbedder` singleton once under a lock, FastAPI remains
  non-blocking while avoiding redundant model reloads per query.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Optional

import numpy as np

from ml_pipeline.embedder import CLIPEmbedder


class AsyncTextEncoderService:
    """Thread-safe singleton CLIP text encoder isolated from the FastAPI event loop."""

    def __init__(self, model_name: str, max_workers: int = 2) -> None:
        self._model_name = model_name
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="clip-text",
        )
        self._lock = threading.Lock()
        self._embedder: Optional[CLIPEmbedder] = None

    def _get_or_init_embedder(self) -> CLIPEmbedder:
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    self._embedder = CLIPEmbedder(model_name=self._model_name)
        return self._embedder

    def warmup(self) -> None:
        """Optionally preload model weights during worker/gateway startup."""
        self._get_or_init_embedder()

    def _encode_sync(self, query: str) -> np.ndarray:
        embedder = self._get_or_init_embedder()
        return embedder.encode_text(query)

    async def encode_query(self, query: str) -> np.ndarray:
        """Encode a natural language query off the asyncio event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._encode_sync, query)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
