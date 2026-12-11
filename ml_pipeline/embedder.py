"""Batched CLIP visual and text embedding engine.

Architectural Notes:
- Model Initialization: Loading `openai/clip-vit-base-patch32` (~600MB weights) takes
  several seconds and allocates significant host/GPU memory. Workers MUST instantiate
  `CLIPEmbedder` once at process startup and reuse it across all jobs.
- Micro-Batching: Pushing 1 frame at a time underutilizes GPU tensor cores due to
  kernel launch overhead; pushing an entire video at once triggers CUDA OOM.
  Micro-batching (default batch_size=32, input shape [32, 3, 224, 224]) hits the
  throughput/VRAM sweet spot.
- L2 Normalization: Normalizing embeddings to unit hypersphere length converts
  cosine similarity into a single dot product (`a @ b.T`).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image

from ml_pipeline.config import detect_best_device


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize 1D or 2D float arrays along the last axis with zero-norm safety."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return (arr / safe_norms).astype(np.float32, copy=False)


class CLIPEmbedder:
    """Persistent HuggingFace CLIP encoder for batched frames and text queries."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | None = None,
        use_fp16_on_cuda: bool = True,
    ) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model_name = model_name
        self.device = device or detect_best_device()
        self.use_fp16 = bool(use_fp16_on_cuda and self.device == "cuda")

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.embedding_dim = int(self.model.config.projection_dim)

    @staticmethod
    def _extract_feature_tensor(output: object) -> "object":
        """Handle both raw Tensor and BaseModelOutputWithPooling across transformers versions."""
        if hasattr(output, "pooler_output") and output.pooler_output is not None:
            return output.pooler_output
        if hasattr(output, "image_embeds") and output.image_embeds is not None:
            return output.image_embeds
        if hasattr(output, "text_embeds") and output.text_embeds is not None:
            return output.text_embeds
        return output

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Encode a micro-batch of RGB PIL Images into L2-normalized [N, 512] vectors."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        inputs = self.processor(images=list(images), return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)

        with self.torch.inference_mode():
            if self.use_fp16:
                with self.torch.autocast(device_type="cuda", dtype=self.torch.float16):
                    raw_features = self.model.get_image_features(pixel_values=pixel_values)
            else:
                raw_features = self.model.get_image_features(pixel_values=pixel_values)

            features = self._extract_feature_tensor(raw_features)
            features = self.torch.nn.functional.normalize(features.float(), p=2, dim=-1)
            embeddings = features.detach().cpu().numpy().astype(np.float32, copy=False)

        return l2_normalize(embeddings)

    def encode_text(self, query: str) -> np.ndarray:
        """Encode a single natural language query into a unit-length [512] vector."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")

        inputs = self.processor(
            text=[cleaned],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        model_inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self.torch.inference_mode():
            if self.use_fp16:
                with self.torch.autocast(device_type="cuda", dtype=self.torch.float16):
                    raw_features = self.model.get_text_features(**model_inputs)
            else:
                raw_features = self.model.get_text_features(**model_inputs)

            features = self._extract_feature_tensor(raw_features)
            features = self.torch.nn.functional.normalize(features.float(), p=2, dim=-1)
            vector = features[0].detach().cpu().numpy().astype(np.float32, copy=False)

        return l2_normalize(vector)
