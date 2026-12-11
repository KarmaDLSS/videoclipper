"""Standalone ML Pipeline for frame extraction, batched CLIP inference, and temporal smoothing."""

from ml_pipeline.config import MLPipelineConfig
from ml_pipeline.embedder import CLIPEmbedder, l2_normalize
from ml_pipeline.extractor import (
    ExtractedFrame,
    VideoMetadata,
    iter_frame_batches,
    iter_video_frames,
    probe_video_metadata,
)
from ml_pipeline.smoothing import (
    HighlightInterval,
    TimelinePoint,
    extract_highlight_intervals,
    smooth_similarity_curve,
)

__all__ = [
    "CLIPEmbedder",
    "ExtractedFrame",
    "HighlightInterval",
    "MLPipelineConfig",
    "TimelinePoint",
    "VideoMetadata",
    "extract_highlight_intervals",
    "iter_frame_batches",
    "iter_video_frames",
    "l2_normalize",
    "probe_video_metadata",
    "smooth_similarity_curve",
]
