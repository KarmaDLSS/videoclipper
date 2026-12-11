import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { HighlightInterval, TimelinePoint } from "../types/api";
import { formatScorePercent, formatTimestamp } from "../utils/format";

interface TemporalHeatmapCanvasProps {
  timeline: TimelinePoint[];
  highlights: HighlightInterval[];
  durationSec: number;
  currentTime: number;
  showRawOverlay: boolean;
  onSeek: (timestampSec: number) => void;
}

interface HoverState {
  x: number;
  timestamp: number;
  smoothedScore: number;
  rawScore: number;
}

function findNearestPoint(timeline: TimelinePoint[], targetTime: number): TimelinePoint | null {
  if (timeline.length === 0) {
    return null;
  }
  let lo = 0;
  let hi = timeline.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (timeline[mid].timestamp < targetTime) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo > 0) {
    const prev = timeline[lo - 1];
    const curr = timeline[lo];
    return Math.abs(prev.timestamp - targetTime) <= Math.abs(curr.timestamp - targetTime)
      ? prev
      : curr;
  }
  return timeline[lo];
}

export const TemporalHeatmapCanvas: React.FC<TemporalHeatmapCanvasProps> = ({
  timeline,
  highlights,
  durationSec,
  currentTime,
  showRawOverlay,
  onSeek,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [canvasWidth, setCanvasWidth] = useState<number>(720);
  const [isScrubbing, setIsScrubbing] = useState<boolean>(false);
  const [hoverState, setHoverState] = useState<HoverState | null>(null);

  const canvasHeight = 104;

  // Dynamic normalization bounds preserve visual contrast across CLIP score ranges
  const { minScore, maxScore } = useMemo(() => {
    if (timeline.length === 0) {
      return { minScore: 0, maxScore: 1 };
    }
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (const pt of timeline) {
      minVal = Math.min(minVal, pt.smoothed_score, showRawOverlay ? pt.raw_score : pt.smoothed_score);
      maxVal = Math.max(maxVal, pt.smoothed_score, showRawOverlay ? pt.raw_score : pt.smoothed_score);
    }
    const span = maxVal - minVal;
    if (span < 0.015) {
      return { minScore: minVal - 0.01, maxScore: maxVal + 0.01 };
    }
    return { minScore: minVal - span * 0.08, maxScore: maxVal + span * 0.08 };
  }, [timeline, showRawOverlay]);

  // Keep canvas width responsive via ResizeObserver
  useEffect(() => {
    const container = containerRef.current;
    if (!container) {
      return;
    }
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          setCanvasWidth(Math.floor(entry.contentRect.width));
        }
      }
    });
    observer.observe(container);
    setCanvasWidth(Math.floor(container.getBoundingClientRect().width) || 720);
    return () => observer.disconnect();
  }, []);

  const effectiveDuration = useMemo(() => {
    if (durationSec > 0) {
      return durationSec;
    }
    if (timeline.length > 0) {
      return Math.max(1, timeline[timeline.length - 1].timestamp);
    }
    return 1;
  }, [durationSec, timeline]);

  const timeToX = useCallback(
    (timeSec: number, width: number): number => {
      const ratio = Math.min(1, Math.max(0, timeSec / effectiveDuration));
      return ratio * width;
    },
    [effectiveDuration],
  );

  const scoreToY = useCallback(
    (score: number, height: number): number => {
      const topPad = 14;
      const bottomPad = 18;
      const usable = Math.max(10, height - topPad - bottomPad);
      const norm = Math.min(1, Math.max(0, (score - minScore) / Math.max(1e-6, maxScore - minScore)));
      return topPad + (1 - norm) * usable;
    },
    [minScore, maxScore],
  );

  // Render Canvas 2D heatmap whenever timeline, playhead, hover, or size changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvasWidth * dpr;
    canvas.height = canvasHeight * dpr;

    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    // 1. Background surface
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, canvasWidth, canvasHeight);

    // 2. Subtle time grid lines & bottom baseline
    const tickCount = 6;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(148, 163, 184, 0.65)";

    for (let i = 1; i < tickCount; i++) {
      const x = (canvasWidth / tickCount) * i;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, canvasHeight - 16);
      ctx.stroke();

      const labelTime = (effectiveDuration / tickCount) * i;
      ctx.fillText(formatTimestamp(labelTime), x + 4, canvasHeight - 4);
    }

    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.beginPath();
    ctx.moveTo(0, canvasHeight - 16);
    ctx.lineTo(canvasWidth, canvasHeight - 16);
    ctx.stroke();

    // 3. Highlight interval cluster bands
    for (const h of highlights) {
      const xStart = timeToX(h.start_time, canvasWidth);
      const xEnd = Math.max(xStart + 3, timeToX(h.end_time, canvasWidth));
      const bandGrad = ctx.createLinearGradient(0, 0, 0, canvasHeight - 16);
      bandGrad.addColorStop(0, "rgba(16, 185, 129, 0.28)");
      bandGrad.addColorStop(1, "rgba(16, 185, 129, 0.05)");
      ctx.fillStyle = bandGrad;
      ctx.fillRect(xStart, 0, xEnd - xStart, canvasHeight - 16);

      // Top highlight bar
      ctx.fillStyle = "#10b981";
      ctx.fillRect(xStart, 0, xEnd - xStart, 3);
    }

    if (timeline.length > 0) {
      // 4. Optional raw un-smoothed signal overlay to illustrate Savitzky-Golay noise suppression
      if (showRawOverlay) {
        ctx.save();
        ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        timeline.forEach((pt, idx) => {
          const x = timeToX(pt.timestamp, canvasWidth);
          const y = scoreToY(pt.raw_score, canvasHeight);
          if (idx === 0) {
            ctx.moveTo(x, y);
          } else {
            ctx.lineTo(x, y);
          }
        });
        ctx.stroke();
        ctx.restore();
      }

      // 5. Continuous heatmap gradient area beneath smoothed curve
      const areaGrad = ctx.createLinearGradient(0, 10, 0, canvasHeight - 16);
      areaGrad.addColorStop(0, "rgba(16, 185, 129, 0.58)");
      areaGrad.addColorStop(0.5, "rgba(245, 158, 11, 0.30)");
      areaGrad.addColorStop(1, "rgba(59, 130, 246, 0.06)");

      ctx.beginPath();
      timeline.forEach((pt, idx) => {
        const x = timeToX(pt.timestamp, canvasWidth);
        const y = scoreToY(pt.smoothed_score, canvasHeight);
        if (idx === 0) {
          ctx.moveTo(x, canvasHeight - 16);
          ctx.lineTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });
      const lastX = timeToX(timeline[timeline.length - 1].timestamp, canvasWidth);
      ctx.lineTo(lastX, canvasHeight - 16);
      ctx.closePath();
      ctx.fillStyle = areaGrad;
      ctx.fill();

      // 6. Smoothed similarity curve stroke
      const lineGrad = ctx.createLinearGradient(0, 10, 0, canvasHeight - 16);
      lineGrad.addColorStop(0, "#34d399");
      lineGrad.addColorStop(0.55, "#fbbf24");
      lineGrad.addColorStop(1, "#60a5fa");

      ctx.beginPath();
      timeline.forEach((pt, idx) => {
        const x = timeToX(pt.timestamp, canvasWidth);
        const y = scoreToY(pt.smoothed_score, canvasHeight);
        if (idx === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.strokeStyle = lineGrad;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // 7. Peak markers for detected highlight intervals
      for (const h of highlights) {
        const px = timeToX(h.peak_time, canvasWidth);
        const py = scoreToY(h.peak_score, canvasHeight);
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = "#10b981";
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#ecfdf5";
        ctx.stroke();
      }
    } else {
      ctx.fillStyle = "rgba(148, 163, 184, 0.6)";
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "Enter a natural language query above to render the temporal similarity heatmap",
        canvasWidth / 2,
        (canvasHeight - 16) / 2 + 4,
      );
      ctx.textAlign = "left";
    }

    // 8. Hover crosshair
    if (hoverState) {
      ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hoverState.x, 0);
      ctx.lineTo(hoverState.x, canvasHeight - 16);
      ctx.stroke();
    }

    // 9. Active video playhead
    const playheadX = timeToX(currentTime, canvasWidth);
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(playheadX, 0);
    ctx.lineTo(playheadX, canvasHeight - 16);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(playheadX, 7, 4, 0, Math.PI * 2);
    ctx.fillStyle = "#f43f5e";
    ctx.fill();

    ctx.restore();
  }, [
    canvasWidth,
    canvasHeight,
    timeline,
    highlights,
    currentTime,
    hoverState,
    showRawOverlay,
    effectiveDuration,
    timeToX,
    scoreToY,
  ]);

  const computeTimeFromPointer = (clientX: number): { x: number; timeSec: number } => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return { x: 0, timeSec: 0 };
    }
    const rect = canvas.getBoundingClientRect();
    const x = Math.min(rect.width, Math.max(0, clientX - rect.left));
    const ratio = rect.width > 0 ? x / rect.width : 0;
    return { x, timeSec: ratio * effectiveDuration };
  };

  const updateHover = (clientX: number): void => {
    const { x, timeSec } = computeTimeFromPointer(clientX);
    const nearest = findNearestPoint(timeline, timeSec);
    setHoverState({
      x,
      timestamp: timeSec,
      smoothedScore: nearest ? nearest.smoothed_score : 0,
      rawScore: nearest ? nearest.raw_score : 0,
    });
  };

  return (
    <div ref={containerRef} className="heatmap-wrapper">
      <canvas
        ref={canvasRef}
        className="heatmap-canvas"
        style={{ width: "100%", height: `${canvasHeight}px` }}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          setIsScrubbing(true);
          const { timeSec } = computeTimeFromPointer(e.clientX);
          onSeek(timeSec);
          updateHover(e.clientX);
        }}
        onPointerMove={(e) => {
          updateHover(e.clientX);
          if (isScrubbing) {
            const { timeSec } = computeTimeFromPointer(e.clientX);
            onSeek(timeSec);
          }
        }}
        onPointerUp={(e) => {
          if (isScrubbing) {
            e.currentTarget.releasePointerCapture(e.pointerId);
            setIsScrubbing(false);
          }
        }}
        onPointerLeave={() => {
          setIsScrubbing(false);
          setHoverState(null);
        }}
      />

      {hoverState && (
        <div
          className="heatmap-tooltip"
          style={{
            left: `${Math.min(Math.max(hoverState.x, 70), Math.max(70, canvasWidth - 70))}px`,
          }}
        >
          <span className="tooltip-time">{formatTimestamp(hoverState.timestamp)}</span>
          {timeline.length > 0 && (
            <span className="tooltip-score">
              Smooth {formatScorePercent(hoverState.smoothedScore)} &middot; Raw{" "}
              {formatScorePercent(hoverState.rawScore)}
            </span>
          )}
        </div>
      )}
    </div>
  );
};
