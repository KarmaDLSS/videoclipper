"""Temporal smoothing and highlight interval extraction for noisy frame similarity curves.

Architectural Notes:
- Raw frame-level CLIP cosine similarities are inherently noisy: a brief camera cut,
  motion blur, or flash frame causes sharp single-frame dropouts that fracture true
  semantic events into fragmented 1-second spikes.
- Applying a Savitzky-Golay filter (polynomial local regression) preserves peak height
  and edge sharpness better than a flat boxcar moving average while suppressing
  high-frequency single-frame jitter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class TimelinePoint:
    """Single point on the temporal similarity curve."""

    timestamp: float
    frame_index: int
    raw_score: float
    smoothed_score: float


@dataclass(frozen=True)
class HighlightInterval:
    """Contiguous high-relevance temporal highlight cluster."""

    start_time: float
    end_time: float
    peak_time: float
    peak_score: float
    mean_score: float


def _savgol_fallback(arr: np.ndarray, window_size: int, polyorder: int) -> np.ndarray:
    """Exact discrete Savitzky-Golay convolution fallback if scipy is unavailable."""
    half = window_size // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    # Vandermonde design matrix: columns [1, x, x^2, ..., x^polyorder]
    design = np.vander(x, N=polyorder + 1, increasing=True)
    pinv = np.linalg.pinv(design)
    coeffs = pinv[0]  # 0th-order row computes smoothed central value

    # Mirror-pad edges identically to scipy's 'interp'/'mirror' boundary behavior
    padded = np.pad(arr.astype(np.float64), pad_width=half, mode="edge")
    return np.convolve(padded, coeffs[::-1], mode="valid").astype(np.float32)


def smooth_similarity_curve(
    scores: Sequence[float],
    window_size: int = 5,
    polyorder: int = 2,
    method: Literal["savgol", "moving_avg"] = "savgol",
) -> np.ndarray:
    """Smooth a 1D chronological similarity vector while handling short edge cases.

    Args:
        scores: Raw cosine similarity scores ordered chronologically by timestamp.
        window_size: Filter kernel width (auto-adjusted to odd integer <= len(scores)).
        polyorder: Polynomial degree for Savitzky-Golay (clamped < effective window).
        method: Either `"savgol"` (default, peak-preserving) or `"moving_avg"`.
    """
    arr = np.asarray(scores, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if n < 3 or window_size <= 1:
        return arr.copy()

    # Clamp window to odd integer in [3, n]
    effective_window = min(window_size, n)
    if effective_window % 2 == 0:
        effective_window -= 1
    if effective_window < 3:
        return arr.copy()

    if method == "moving_avg":
        half = effective_window // 2
        padded = np.pad(arr.astype(np.float64), pad_width=half, mode="edge")
        kernel = np.ones(effective_window, dtype=np.float64) / float(effective_window)
        smoothed = np.convolve(padded, kernel, mode="valid")
        return smoothed.astype(np.float32)

    if method == "savgol":
        effective_poly = min(max(1, polyorder), effective_window - 1)
        try:
            from scipy.signal import savgol_filter

            smoothed = savgol_filter(
                arr.astype(np.float64),
                window_length=effective_window,
                polyorder=effective_poly,
                mode="interp",
            )
            return smoothed.astype(np.float32)
        except ImportError:
            return _savgol_fallback(arr, effective_window, effective_poly)

    raise ValueError(f"Unsupported smoothing method: {method!r}")


def extract_highlight_intervals(
    timestamps: Sequence[float],
    raw_scores: Sequence[float],
    smoothed_scores: Sequence[float],
    threshold: Optional[float] = None,
    top_k: int = 6,
    merge_gap_sec: float = 3.0,
    min_duration_sec: float = 1.0,
) -> List[HighlightInterval]:
    """Identify contiguous highlight clusters from a smoothed similarity timeline.

    When `threshold` is omitted, uses an adaptive threshold based on mean + 0.75 * std
    (bounded above a floor) so queries with different baseline CLIP score distributions
    still surface meaningful relative peaks.
    """
    n = len(timestamps)
    if n == 0 or len(raw_scores) != n or len(smoothed_scores) != n:
        return []

    ts = np.asarray(timestamps, dtype=np.float64)
    smooth = np.asarray(smoothed_scores, dtype=np.float64)

    if threshold is not None:
        cutoff = float(threshold)
    else:
        mean_val = float(np.mean(smooth))
        std_val = float(np.std(smooth))
        max_val = float(np.max(smooth))
        # Adaptive cutoff: captures prominent peaks above background noise.
        # If the curve is nearly flat, fall back near the top 15% of its dynamic range.
        if std_val > 1e-4:
            cutoff = min(max_val - 1e-4, mean_val + 0.75 * std_val)
        else:
            cutoff = max_val - 0.01

    active_indices = np.where(smooth >= cutoff)[0]
    if active_indices.size == 0:
        # Always surface at least the global peak frame if scores exist
        peak_idx = int(np.argmax(smooth))
        t = float(ts[peak_idx])
        s = float(smooth[peak_idx])
        return [
            HighlightInterval(
                start_time=round(t, 2),
                end_time=round(t + min_duration_sec, 2),
                peak_time=round(t, 2),
                peak_score=round(s, 4),
                mean_score=round(s, 4),
            )
        ]

    # Group contiguous active indices, merging clusters separated by <= merge_gap_sec
    clusters: List[List[int]] = [[int(active_indices[0])]]
    for idx in active_indices[1:]:
        idx_int = int(idx)
        prev_idx = clusters[-1][-1]
        if (ts[idx_int] - ts[prev_idx]) <= merge_gap_sec:
            clusters[-1].append(idx_int)
        else:
            clusters.append([idx_int])

    intervals: List[HighlightInterval] = []
    for cluster in clusters:
        start_idx = cluster[0]
        end_idx = cluster[-1]
        slice_scores = smooth[start_idx : end_idx + 1]
        slice_ts = ts[start_idx : end_idx + 1]

        local_peak_offset = int(np.argmax(slice_scores))
        start_time = float(slice_ts[0])
        end_time = max(float(slice_ts[-1]), start_time + min_duration_sec)
        peak_time = float(slice_ts[local_peak_offset])
        peak_score = float(slice_scores[local_peak_offset])
        mean_score = float(np.mean(slice_scores))

        intervals.append(
            HighlightInterval(
                start_time=round(start_time, 2),
                end_time=round(end_time, 2),
                peak_time=round(peak_time, 2),
                peak_score=round(peak_score, 4),
                mean_score=round(mean_score, 4),
            )
        )

    intervals.sort(key=lambda item: item.peak_score, reverse=True)
    return intervals[: max(1, top_k)]
