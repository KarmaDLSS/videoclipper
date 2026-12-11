"""Configuration dataclasses for the Vision RAG ML pipeline."""

from dataclasses import dataclass
from typing import Literal, Optional


def detect_best_device() -> str:
    """Detect the optimal compute device without hard-failing if torch is absent."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


@dataclass(frozen=True)
class MLPipelineConfig:
    """Centralized configuration for frame extraction, CLIP inference, and smoothing."""

    model_name: str = "openai/clip-vit-base-patch32"
    embedding_dim: int = 512
    sample_fps: float = 1.0
    batch_size: int = 32
    scene_change_threshold: Optional[float] = None
    smoothing_method: Literal["savgol", "moving_avg"] = "savgol"
    smoothing_window: int = 5
    smoothing_polyorder: int = 2
    highlight_threshold: Optional[float] = None
    top_k_highlights: int = 6
    merge_gap_sec: float = 3.0
    min_highlight_duration_sec: float = 1.0
    use_fp16_on_cuda: bool = True
    device: Optional[str] = None

    def resolved_device(self) -> str:
        """Return explicit device or auto-detect CUDA/MPS/CPU."""
        return self.device if self.device else detect_best_device()
