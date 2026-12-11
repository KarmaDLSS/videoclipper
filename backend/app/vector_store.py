"""Qdrant vector database client wrappers for synchronous Celery indexing and async FastAPI search.

Architectural Notes:
- Payload Indexing: Creating a keyword payload index on `video_id` enables Qdrant's
  HNSW graph traversal to pre-filter candidates to a single video in O(log N) time
  rather than scanning unrelated videos.
- Deterministic Point IDs: Generating UUIDv5 from `f"{video_id}:{frame_index}"`
  makes Celery task retries completely idempotent—re-upserting overwrites cleanly
  without duplicating frame vectors.
- Timeline Retrieval: `query_points` returns all matching frame vectors for the
  target `video_id` scored via cosine similarity, which we sort chronologically
  by `timestamp` prior to Savitzky-Golay smoothing.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models as qmodels


@dataclass(frozen=True)
class ScoredFramePoint:
    """Raw similarity point returned from Qdrant for a single video frame."""

    frame_index: int
    timestamp: float
    score: float


def deterministic_point_id(video_id: str, frame_index: int) -> str:
    """Generate a deterministic UUID5 string so retries are idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{video_id}:{frame_index}"))


def ensure_qdrant_collection(
    client: QdrantClient,
    collection_name: str,
    embedding_dim: int = 512,
) -> None:
    """Create the Qdrant collection and `video_id` payload index if missing."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=embedding_dim,
                distance=qmodels.Distance.COSINE,
            ),
        )

    # Ensure payload index on `video_id` (idempotent in Qdrant)
    client.create_payload_index(
        collection_name=collection_name,
        field_name="video_id",
        field_schema=qmodels.PayloadSchemaType.KEYWORD,
    )


def upsert_frame_embeddings(
    client: QdrantClient,
    collection_name: str,
    video_id: str,
    frame_indices: Sequence[int],
    timestamps: Sequence[float],
    embeddings: np.ndarray,
    duration_sec: float,
    batch_size: int = 128,
) -> int:
    """Upsert L2-normalized frame embeddings into Qdrant in bounded batches."""
    total = len(frame_indices)
    if total == 0:
        return 0

    points: List[qmodels.PointStruct] = []
    for idx, ts, vec in zip(frame_indices, timestamps, embeddings):
        points.append(
            qmodels.PointStruct(
                id=deterministic_point_id(video_id, int(idx)),
                vector=vec.tolist(),
                payload={
                    "video_id": video_id,
                    "frame_index": int(idx),
                    "timestamp": float(ts),
                    "duration": float(duration_sec),
                },
            )
        )
        if len(points) >= batch_size:
            client.upsert(collection_name=collection_name, points=points, wait=True)
            points = []

    if points:
        client.upsert(collection_name=collection_name, points=points, wait=True)

    return total


async def query_video_timeline(
    client: AsyncQdrantClient,
    collection_name: str,
    video_id: str,
    query_vector: np.ndarray,
    max_points: int = 50_000,
) -> List[ScoredFramePoint]:
    """Query Qdrant for all indexed frames of `video_id` sorted chronologically."""
    video_filter = qmodels.Filter(
        must=[
            qmodels.FieldCondition(
                key="video_id",
                match=qmodels.MatchValue(value=video_id),
            )
        ]
    )

    response = await client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        query_filter=video_filter,
        limit=max_points,
        with_payload=True,
        with_vectors=False,
    )

    scored: List[ScoredFramePoint] = []
    for hit in response.points:
        payload = hit.payload or {}
        scored.append(
            ScoredFramePoint(
                frame_index=int(payload.get("frame_index", 0)),
                timestamp=float(payload.get("timestamp", 0.0)),
                score=float(hit.score),
            )
        )

    scored.sort(key=lambda item: (item.timestamp, item.frame_index))
    return scored


async def delete_video_vectors(
    client: AsyncQdrantClient,
    collection_name: str,
    video_id: str,
) -> None:
    """Delete all Qdrant vectors associated with `video_id`."""
    await client.delete(
        collection_name=collection_name,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="video_id",
                        match=qmodels.MatchValue(value=video_id),
                    )
                ]
            )
        ),
        wait=True,
    )
