"""Asynchronous Celery tasks for OpenCV decoding, batched CLIP inference, and Qdrant indexing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from backend.app.config import get_settings
from backend.app.schemas import VideoStatusEnum
from backend.app.storage import update_video_record
from backend.app.vector_store import upsert_frame_embeddings
from backend.app.worker import celery_app, get_worker_embedder, get_worker_qdrant
from ml_pipeline.extractor import iter_frame_batches, probe_video_metadata

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="backend.app.tasks.process_video_task")
def process_video_task(
    self: Any,
    video_id: str,
    video_path: str,
    sample_fps: float = 1.0,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Extract sampled frames, compute batched L2-normalized CLIP vectors, and upsert to Qdrant.

    Progress milestones are published to Celery's Redis result backend so FastAPI's
    `GET /tasks/{task_id}` endpoint can report real-time progress without blocking.
    """
    settings = get_settings()
    path = Path(video_path)

    def publish_progress(
        stage: str,
        progress: float,
        frames_processed: int,
        total_frames: int,
        duration_sec: float,
    ) -> None:
        self.update_state(
            state="PROGRESS",
            meta={
                "video_id": video_id,
                "stage": stage,
                "progress": round(min(100.0, max(0.0, progress)), 1),
                "frames_processed": frames_processed,
                "total_frames": total_frames,
                "duration_sec": round(duration_sec, 2),
            },
        )

    try:
        publish_progress("Extracting frames", 2.0, 0, 0, 0.0)
        meta = probe_video_metadata(path, sample_fps=sample_fps)
        total_estimated = max(1, meta.estimated_sampled_frames)

        update_video_record(
            settings.video_dir,
            video_id,
            status=VideoStatusEnum.INDEXING,
            duration_sec=round(meta.duration_sec, 3),
            fps=round(meta.fps, 3),
            width=meta.width,
            height=meta.height,
        )

        embedder = get_worker_embedder()
        qdrant = get_worker_qdrant()

        processed_count = 0
        publish_progress(
            "Generating embeddings 0%",
            5.0,
            0,
            total_estimated,
            meta.duration_sec,
        )

        for batch in iter_frame_batches(
            video_path=path,
            batch_size=batch_size,
            sample_fps=sample_fps,
        ):
            images = [item.image for item in batch]
            frame_indices = [item.frame_index for item in batch]
            timestamps = [item.timestamp_sec for item in batch]

            # Micro-batched forward pass under torch.inference_mode()
            embeddings = embedder.encode_images(images)

            upsert_frame_embeddings(
                client=qdrant,
                collection_name=settings.qdrant_collection,
                video_id=video_id,
                frame_indices=frame_indices,
                timestamps=timestamps,
                embeddings=embeddings,
                duration_sec=meta.duration_sec,
                batch_size=settings.qdrant_upsert_batch_size,
            )

            processed_count += len(batch)
            # Map inference progress across 5% -> 98%
            pct = 5.0 + 93.0 * min(1.0, processed_count / float(total_estimated))
            display_pct = int(round(min(99.0, (processed_count / float(total_estimated)) * 100.0)))
            publish_progress(
                f"Generating embeddings {display_pct}%",
                pct,
                processed_count,
                max(total_estimated, processed_count),
                meta.duration_sec,
            )

        update_video_record(
            settings.video_dir,
            video_id,
            status=VideoStatusEnum.READY,
            indexed_frames=processed_count,
            duration_sec=round(meta.duration_sec, 3),
            error=None,
        )

        result_payload = {
            "video_id": video_id,
            "stage": "Indexing complete",
            "progress": 100.0,
            "frames_processed": processed_count,
            "total_frames": processed_count,
            "duration_sec": round(meta.duration_sec, 2),
        }
        return result_payload

    except Exception as exc:
        logger.exception("Video indexing failed for video_id=%s", video_id)
        update_video_record(
            settings.video_dir,
            video_id,
            status=VideoStatusEnum.FAILED,
            error=str(exc),
        )
        raise
