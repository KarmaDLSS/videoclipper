"""Streaming OpenCV video frame extractor with bounded memory footprint.

Architectural Notes:
- Never load all video frames into RAM at once: a 1-hour 1080p video at 1 FPS
  holds ~3,600 uncompressed RGB frames (~22 GB raw). Instead, we yield frames
  through a Python generator and group them into fixed-size micro-batches.
- Use `cap.grab()` for skipped frames and `cap.retrieve()` only on sampled frames
  to bypass expensive YUV->BGR software color decoding on non-sampled frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VideoMetadata:
    """Container metadata extracted via OpenCV before frame sampling."""

    fps: float
    total_frames: int
    duration_sec: float
    width: int
    height: int
    estimated_sampled_frames: int


@dataclass
class ExtractedFrame:
    """Single sampled video frame converted to RGB PIL Image."""

    frame_index: int
    timestamp_sec: float
    image: Image.Image


def probe_video_metadata(video_path: str | Path, sample_fps: float = 1.0) -> VideoMetadata:
    """Inspect video stream metadata without decoding frame pixels."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV failed to open video file: {path}")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 30.0
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        width = max(0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = max(0, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        duration_sec = (total_frames / fps) if total_frames > 0 else 0.0
        stride = max(1, int(round(fps / sample_fps)))
        estimated_sampled = max(1, math.ceil(total_frames / stride)) if total_frames > 0 else 0
        return VideoMetadata(
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration_sec,
            width=width,
            height=height,
            estimated_sampled_frames=estimated_sampled,
        )
    finally:
        cap.release()


def _normalized_histogram_diff(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Compute bounded [0, 1] histogram distance to detect hard scene cuts."""
    prev_hist = cv2.calcHist([prev_gray], [0], None, [64], [0, 256])
    curr_hist = cv2.calcHist([curr_gray], [0], None, [64], [0, 256])
    cv2.normalize(prev_hist, prev_hist)
    cv2.normalize(curr_hist, curr_hist)
    # Bhattacharyya distance returns 0.0 for identical distributions, 1.0 for disjoint.
    return float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))


def iter_video_frames(
    video_path: str | Path,
    sample_fps: float = 1.0,
    scene_change_threshold: Optional[float] = None,
    max_dimension: Optional[int] = 640,
) -> Iterator[ExtractedFrame]:
    """Stream RGB PIL frames at fixed FPS or adaptive scene-change boundaries.

    Args:
        video_path: Path to the video file on disk.
        sample_fps: Target sampling frequency in frames per second (default: 1.0).
        scene_change_threshold: Optional Bhattacharyya histogram distance [0, 1]
            above which an intermediate frame is also emitted as a scene cut.
        max_dimension: Optional longest-edge downscale before converting to PIL
            to shrink CPU->GPU transfer overhead while keeping >= 224px for CLIP.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV failed to open video file: {path}")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 30.0
        frame_stride = max(1, int(round(fps / sample_fps)))
        prev_gray: Optional[np.ndarray] = None
        frame_idx = 0

        while True:
            # `grab()` advances the demuxer/decoder without full YUV->BGR conversion.
            grabbed = cap.grab()
            if not grabbed:
                break

            is_interval_frame = (frame_idx % frame_stride) == 0
            should_decode = is_interval_frame or scene_change_threshold is not None

            if should_decode:
                ok, frame_bgr = cap.retrieve()
                if not ok or frame_bgr is None:
                    frame_idx += 1
                    continue

                emit_frame = is_interval_frame
                if scene_change_threshold is not None:
                    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    if prev_gray is None:
                        emit_frame = True
                    else:
                        diff = _normalized_histogram_diff(prev_gray, gray)
                        if diff >= scene_change_threshold:
                            emit_frame = True
                    if emit_frame:
                        prev_gray = gray

                if emit_frame:
                    if max_dimension is not None and max_dimension >= 224:
                        h, w = frame_bgr.shape[:2]
                        longest = max(h, w)
                        if longest > max_dimension:
                            scale = max_dimension / float(longest)
                            new_w = max(224, int(round(w * scale)))
                            new_h = max(224, int(round(h * scale)))
                            frame_bgr = cv2.resize(
                                frame_bgr,
                                (new_w, new_h),
                                interpolation=cv2.INTER_AREA,
                            )

                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    # Prefer container PTS if valid; fall back to deterministic frame_idx / fps.
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    timestamp_sec = (
                        pos_msec / 1000.0
                        if math.isfinite(pos_msec) and pos_msec > 0.0
                        else frame_idx / fps
                    )
                    yield ExtractedFrame(
                        frame_index=frame_idx,
                        timestamp_sec=round(timestamp_sec, 3),
                        image=pil_img,
                    )

            frame_idx += 1
    finally:
        cap.release()


def iter_frame_batches(
    video_path: str | Path,
    batch_size: int = 32,
    sample_fps: float = 1.0,
    scene_change_threshold: Optional[float] = None,
    max_dimension: Optional[int] = 640,
) -> Iterator[List[ExtractedFrame]]:
    """Yield bounded micro-batches of ExtractedFrame objects to prevent OOM."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    batch: List[ExtractedFrame] = []
    for frame in iter_video_frames(
        video_path=video_path,
        sample_fps=sample_fps,
        scene_change_threshold=scene_change_threshold,
        max_dimension=max_dimension,
    ):
        batch.append(frame)
        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch
