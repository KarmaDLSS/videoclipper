"""Phase 1 — Local ML Sandbox for Vision RAG Pipeline Verification.

Standalone CLI verifying:
  1. OpenCV streaming 1 FPS frame extraction
  2. Micro-batched CLIP visual embedding inference (batch_size=32)
  3. In-memory L2-normalized cosine similarity against natural language queries
  4. Savitzky-Golay temporal smoothing and highlight interval extraction
  5. Stage-by-stage latency and throughput benchmarking

Usage:
  python -m ml_pipeline.sandbox --video path/to/video.mp4 --query "a red car speeding down a highway"
  python -m ml_pipeline.sandbox --demo --query "bright red rectangle" --query "blue circle"
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np

from ml_pipeline.config import MLPipelineConfig
from ml_pipeline.embedder import CLIPEmbedder
from ml_pipeline.extractor import iter_frame_batches, probe_video_metadata
from ml_pipeline.smoothing import extract_highlight_intervals, smooth_similarity_curve


def generate_demo_video(output_path: Path, duration_sec: int = 12, fps: int = 10) -> Path:
    """Create a synthetic 12-second color-coded MP4 clip for zero-dependency sandbox testing."""
    width, height = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize OpenCV VideoWriter at {output_path}")

    try:
        total_frames = duration_sec * fps
        for i in range(total_frames):
            sec = i / float(fps)
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            if 0.0 <= sec < 4.0:
                # Dark night scene with moving white bar
                frame[:, :] = (20, 20, 30)
                cv2.rectangle(frame, (40 + i * 2, 90), (120 + i * 2, 150), (240, 240, 240), -1)
            elif 4.0 <= sec < 8.0:
                # Bright red scene (BGR: blue=20, green=20, red=230)
                frame[:, :] = (20, 20, 230)
                cv2.rectangle(frame, (80, 60), (240, 180), (0, 0, 255), -1)
            else:
                # Ocean blue scene with yellow circle
                frame[:, :] = (210, 90, 20)
                cv2.circle(frame, (160, 120), 55, (0, 230, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    return output_path


def run_sandbox(
    video_path: Path,
    queries: Sequence[str],
    sample_fps: float = 1.0,
    batch_size: int = 32,
    top_k: int = 5,
    smoothing_window: int = 5,
) -> None:
    """Execute full Phase 1 local Vision RAG pipeline and print latency metrics."""
    config = MLPipelineConfig(
        sample_fps=sample_fps,
        batch_size=batch_size,
        smoothing_window=smoothing_window,
        top_k_highlights=top_k,
    )

    print(f"[1/4] Probing video metadata: {video_path}")
    meta = probe_video_metadata(video_path, sample_fps=config.sample_fps)
    print(
        f"      FPS={meta.fps:.2f}, Duration={meta.duration_sec:.2f}s, "
        f"Resolution={meta.width}x{meta.height}, Est. sampled frames={meta.estimated_sampled_frames}"
    )

    t_model_start = time.perf_counter()
    embedder = CLIPEmbedder(
        model_name=config.model_name,
        device=config.resolved_device(),
        use_fp16_on_cuda=config.use_fp16_on_cuda,
    )
    t_model_elapsed = time.perf_counter() - t_model_start
    print(f"[2/4] Loaded {config.model_name} on device='{embedder.device}' in {t_model_elapsed:.2f}s")

    t_infer_start = time.perf_counter()
    timestamps: List[float] = []
    frame_indices: List[int] = []
    embedding_chunks: List[np.ndarray] = []

    for batch in iter_frame_batches(
        video_path=video_path,
        batch_size=config.batch_size,
        sample_fps=config.sample_fps,
    ):
        images = [item.image for item in batch]
        batch_vecs = embedder.encode_images(images)
        embedding_chunks.append(batch_vecs)
        timestamps.extend(item.timestamp_sec for item in batch)
        frame_indices.extend(item.frame_index for item in batch)

    if not embedding_chunks:
        print("No frames could be decoded from the input video.")
        sys.exit(1)

    frame_matrix = np.vstack(embedding_chunks)  # Shape: (N, 512), L2-normalized
    t_infer_elapsed = time.perf_counter() - t_infer_start
    throughput = len(timestamps) / max(t_infer_elapsed, 1e-6)
    print(
        f"[3/4] Extracted & embedded {len(timestamps)} frames (shape={frame_matrix.shape}) "
        f"in {t_infer_elapsed:.2f}s ({throughput:.1f} sampled frames/sec)"
    )

    print("[4/4] Running natural language queries + Savitzky-Golay smoothing:")
    for query in queries:
        t_q_start = time.perf_counter()
        text_vec = embedder.encode_text(query)
        raw_scores = (frame_matrix @ text_vec).astype(np.float32)
        smoothed = smooth_similarity_curve(
            raw_scores,
            window_size=config.smoothing_window,
            polyorder=config.smoothing_polyorder,
            method=config.smoothing_method,
        )
        highlights = extract_highlight_intervals(
            timestamps=timestamps,
            raw_scores=raw_scores,
            smoothed_scores=smoothed,
            top_k=config.top_k_highlights,
            merge_gap_sec=config.merge_gap_sec,
            min_duration_sec=config.min_highlight_duration_sec,
        )
        t_q_ms = (time.perf_counter() - t_q_start) * 1000.0

        print(f"\n  Query: {query!r} (search+smooth latency: {t_q_ms:.2f} ms)")
        top_frame_order = np.argsort(raw_scores)[::-1][:top_k]
        print("  Top raw timestamps:")
        for rank, idx in enumerate(top_frame_order, start=1):
            print(
                f"    #{rank}: t={timestamps[idx]:6.2f}s (frame {frame_indices[idx]:5d}) "
                f"| raw={raw_scores[idx]:.4f} | smoothed={smoothed[idx]:.4f}"
            )

        print("  Extracted highlight intervals:")
        for idx_h, h in enumerate(highlights, start=1):
            print(
                f"    [{idx_h}] {h.start_time:6.2f}s -> {h.end_time:6.2f}s "
                f"(peak @ {h.peak_time:6.2f}s, peak={h.peak_score:.4f}, mean={h.mean_score:.4f})"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 Local Vision RAG ML Sandbox (OpenCV + Batched CLIP + Smoothing)"
    )
    parser.add_argument("--video", type=Path, help="Path to local video file (.mp4, .mov, etc.)")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate a synthetic 12s test video in a temp directory and run queries on it.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        required=True,
        help="Natural language query (pass multiple times for batch evaluation).",
    )
    parser.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate (default: 1.0)")
    parser.add_argument("--batch-size", type=int, default=32, help="CLIP micro-batch size (default: 32)")
    parser.add_argument("--top-k", type=int, default=5, help="Top timestamps/highlights to print")
    parser.add_argument("--smoothing-window", type=int, default=5, help="Savitzky-Golay window size")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not args.demo and args.video is None:
        print("Error: Provide either --video <path> or --demo.", file=sys.stderr)
        sys.exit(2)

    if args.demo:
        with tempfile.TemporaryDirectory() as tmp_dir:
            demo_path = generate_demo_video(Path(tmp_dir) / "sandbox_demo.mp4")
            run_sandbox(
                video_path=demo_path,
                queries=args.queries,
                sample_fps=args.fps,
                batch_size=args.batch_size,
                top_k=args.top_k,
                smoothing_window=args.smoothing_window,
            )
    else:
        run_sandbox(
            video_path=args.video,
            queries=args.queries,
            sample_fps=args.fps,
            batch_size=args.batch_size,
            top_k=args.top_k,
            smoothing_window=args.smoothing_window,
        )


if __name__ == "__main__":
    main()
