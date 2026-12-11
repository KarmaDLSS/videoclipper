"""Unit tests for the ML pipeline (OpenCV extractor, L2 normalization, temporal smoothing)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ml_pipeline.embedder import l2_normalize
from ml_pipeline.extractor import iter_frame_batches, probe_video_metadata
from ml_pipeline.smoothing import extract_highlight_intervals, smooth_similarity_curve


def _create_synthetic_mp4(path: Path, duration_sec: int = 6, fps: int = 10) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (160, 120))
    assert writer.isOpened()
    try:
        for i in range(duration_sec * fps):
            frame = np.full((120, 160, 3), fill_value=(i * 4) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_probe_and_stream_frame_batches(tmp_path: Path) -> None:
    video_path = _create_synthetic_mp4(tmp_path / "sample.mp4", duration_sec=5, fps=10)
    meta = probe_video_metadata(video_path, sample_fps=1.0)
    assert meta.fps == pytest.approx(10.0, rel=0.1)
    assert meta.total_frames == 50
    assert meta.width == 160
    assert meta.height == 120
    assert meta.estimated_sampled_frames == 5

    batches = list(iter_frame_batches(video_path, batch_size=2, sample_fps=1.0))
    assert len(batches) == 3  # 2 + 2 + 1
    assert [len(b) for b in batches] == [2, 2, 1]
    all_frames = [frame for b in batches for frame in b]
    assert [f.frame_index for f in all_frames] == [0, 10, 20, 30, 40]
    assert all_frames[0].image.mode == "RGB"
    assert all_frames[0].image.size == (160, 120)


def test_l2_normalize_handles_zero_and_unit_vectors() -> None:
    vecs = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(vecs)
    assert normed.shape == (2, 2)
    assert np.linalg.norm(normed[0]) == pytest.approx(1.0, abs=1e-6)
    assert normed[0, 0] == pytest.approx(0.6, abs=1e-6)
    assert normed[0, 1] == pytest.approx(0.8, abs=1e-6)
    assert np.all(np.isfinite(normed[1]))


def test_smoothing_suppresses_single_frame_noise_and_extracts_highlights() -> None:
    timestamps = [float(t) for t in range(20)]
    # Clear plateau from t=8..13 with a single-frame dropout at t=10
    raw = [
        0.10, 0.11, 0.09, 0.12, 0.10, 0.11, 0.12, 0.14,
        0.42, 0.45, 0.12, 0.46, 0.44, 0.40,
        0.13, 0.10, 0.11, 0.09, 0.10, 0.11,
    ]
    smoothed = smooth_similarity_curve(raw, window_size=5, polyorder=2, method="savgol")
    assert smoothed.shape == (20,)
    # Dropout at t=10 should be substantially lifted by neighbors
    assert smoothed[10] > 0.25

    highlights = extract_highlight_intervals(
        timestamps=timestamps,
        raw_scores=raw,
        smoothed_scores=smoothed,
        threshold=0.25,
        top_k=3,
        merge_gap_sec=3.0,
    )
    assert len(highlights) == 1
    assert highlights[0].start_time <= 9.0
    assert highlights[0].end_time >= 13.0
    assert highlights[0].peak_score >= 0.35


def test_smoothing_handles_short_sequences() -> None:
    short = smooth_similarity_curve([0.2, 0.8], window_size=5)
    assert short.tolist() == pytest.approx([0.2, 0.8], abs=1e-5)

    empty = smooth_similarity_curve([], window_size=5)
    assert empty.size == 0
