import React, { useEffect, useRef, useState } from "react";
import { Pause, Play, Search, Sparkles, Volume2, VolumeX } from "lucide-react";
import { buildApiUrl, searchVideoTimeline } from "../api/client";
import type { SearchResponse, SmoothingMethod, VideoRecord } from "../types/api";
import { formatScorePercent, formatTimestamp } from "../utils/format";
import { TemporalHeatmapCanvas } from "./TemporalHeatmapCanvas";

interface VideoSearchPlayerProps {
  video: VideoRecord | null;
}

const EXAMPLE_QUERIES = [
  "a red car speeding down a highway",
  "person writing on a whiteboard",
  "bright explosion or fire scene",
  "close-up of a smiling face",
];

export const VideoSearchPlayer: React.FC<VideoSearchPlayerProps> = ({ video }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const [query, setQuery] = useState<string>("");
  const [smoothingMethod, setSmoothingMethod] = useState<SmoothingMethod>("savgol");
  const [smoothingWindow, setSmoothingWindow] = useState<number>(5);
  const [showRawOverlay, setShowRawOverlay] = useState<boolean>(true);

  const [isSearching, setIsSearching] = useState<boolean>(false);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isMuted, setIsMuted] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [durationSec, setDurationSec] = useState<number>(0);

  // Reset search state when switching active video
  useEffect(() => {
    setSearchResult(null);
    setSearchError(null);
    setCurrentTime(0);
    setIsPlaying(false);
    setDurationSec(video?.duration_sec ?? 0);
  }, [video?.video_id, video?.duration_sec]);

  const seekToTime = (targetSec: number, autoPlay = false): void => {
    const el = videoRef.current;
    if (!el) {
      return;
    }
    const clamped = Math.max(0, Math.min(targetSec, el.duration || durationSec || targetSec));
    el.currentTime = clamped;
    setCurrentTime(clamped);
    if (autoPlay) {
      void el.play().catch(() => undefined);
    }
  };

  const togglePlayPause = (): void => {
    const el = videoRef.current;
    if (!el) {
      return;
    }
    if (el.paused) {
      void el.play().catch(() => undefined);
    } else {
      el.pause();
    }
  };

  const toggleMute = (): void => {
    const el = videoRef.current;
    if (!el) {
      return;
    }
    el.muted = !el.muted;
    setIsMuted(el.muted);
  };

  const runSearch = async (overrideQuery?: string): Promise<void> => {
    if (!video) {
      return;
    }
    const activeQuery = (overrideQuery ?? query).trim();
    if (!activeQuery) {
      return;
    }
    if (overrideQuery !== undefined) {
      setQuery(overrideQuery);
    }

    setIsSearching(true);
    setSearchError(null);
    try {
      const response = await searchVideoTimeline({
        video_id: video.video_id,
        query: activeQuery,
        smoothing_method: smoothingMethod,
        smoothing_window: smoothingWindow,
        top_k: 6,
      });
      setSearchResult(response);
      if (response.highlights.length > 0) {
        seekToTime(response.highlights[0].start_time, false);
      }
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : "Search request failed.");
    } finally {
      setIsSearching(false);
    }
  };

  if (!video) {
    return (
      <section className="panel player-panel empty-player">
        <Sparkles size={32} className="text-accent" />
        <h2>Select or Upload a Video to Search</h2>
        <p className="muted">
          Once frame embeddings are indexed into Qdrant, query any visual moment in natural
          language and scrub through the interactive Canvas similarity heatmap.
        </p>
      </section>
    );
  }

  const effectiveDuration = durationSec > 0 ? durationSec : video.duration_sec;
  const videoSrc = buildApiUrl(video.stream_url);

  return (
    <section className="panel player-panel">
      <div className="panel-header">
        <div>
          <h2>2. Multimodal Search &amp; Temporal Heatmap</h2>
          <p className="muted">
            Active asset: <code>{video.filename}</code> &middot; {video.indexed_frames} indexed
            frames ({video.sample_fps} FPS)
          </p>
        </div>

        {searchResult && (
          <div className="latency-badges">
            <span>Encode: {searchResult.latency.text_encode_ms.toFixed(1)} ms</span>
            <span>Qdrant: {searchResult.latency.vector_query_ms.toFixed(1)} ms</span>
            <span>Smooth: {searchResult.latency.smoothing_ms.toFixed(1)} ms</span>
          </div>
        )}
      </div>

      {/* Natural Language Query Bar */}
      <form
        className="search-bar"
        onSubmit={(e) => {
          e.preventDefault();
          void runSearch();
        }}
      >
        <div className="search-input-wrap">
          <Search size={18} className="search-icon" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder='Describe a visual scene (e.g., "a red car speeding down a highway")'
            disabled={video.status !== "ready" || isSearching}
          />
        </div>

        <select
          aria-label="Smoothing algorithm"
          value={smoothingMethod}
          onChange={(e) => setSmoothingMethod(e.target.value as SmoothingMethod)}
        >
          <option value="savgol">Savitzky-Golay</option>
          <option value="moving_avg">Moving Avg</option>
        </select>

        <select
          aria-label="Smoothing window"
          value={smoothingWindow}
          onChange={(e) => setSmoothingWindow(Number(e.target.value))}
        >
          <option value={3}>Window 3</option>
          <option value={5}>Window 5</option>
          <option value={9}>Window 9</option>
        </select>

        <button
          type="submit"
          className="btn btn-primary"
          disabled={video.status !== "ready" || isSearching || !query.trim()}
        >
          {isSearching ? "Searching..." : "Search"}
        </button>
      </form>

      <div className="preset-chips">
        {EXAMPLE_QUERIES.map((example) => (
          <button
            key={example}
            type="button"
            className="chip-btn"
            disabled={video.status !== "ready" || isSearching}
            onClick={() => void runSearch(example)}
          >
            {example}
          </button>
        ))}
        <label className="overlay-toggle">
          <input
            type="checkbox"
            checked={showRawOverlay}
            onChange={(e) => setShowRawOverlay(e.target.checked)}
          />
          Show raw frame noise
        </label>
      </div>

      {video.status !== "ready" && (
        <div className="alert-info">
          Video status is <strong>{video.status}</strong>. Search activates as soon as the Celery
          worker completes indexing.
        </div>
      )}

      {searchError && <div className="alert-error">{searchError}</div>}

      {/* Custom HTML5 Video Player + Aligned Seek Bar + Canvas Heatmap */}
      <div className="video-stage">
        <video
          ref={videoRef}
          src={videoSrc}
          className="video-element"
          preload="metadata"
          onClick={togglePlayPause}
          onLoadedMetadata={(e) => {
            const el = e.currentTarget;
            if (Number.isFinite(el.duration) && el.duration > 0) {
              setDurationSec(el.duration);
            }
          }}
          onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onEnded={() => setIsPlaying(false)}
        />

        {/* Custom Transport Controls & Aligned Seek Bar */}
        <div className="transport-bar">
          <button
            type="button"
            className="icon-btn"
            onClick={togglePlayPause}
            aria-label={isPlaying ? "Pause" : "Play"}
          >
            {isPlaying ? <Pause size={18} /> : <Play size={18} />}
          </button>

          <span className="time-readout">
            {formatTimestamp(currentTime)} / {formatTimestamp(effectiveDuration)}
          </span>

          <input
            type="range"
            className="seek-slider"
            min={0}
            max={Math.max(1, effectiveDuration)}
            step={0.1}
            value={Math.min(currentTime, Math.max(1, effectiveDuration))}
            onChange={(e) => seekToTime(Number(e.target.value), false)}
            aria-label="Video seek bar"
          />

          <button
            type="button"
            className="icon-btn"
            onClick={toggleMute}
            aria-label={isMuted ? "Unmute" : "Mute"}
          >
            {isMuted ? <VolumeX size={18} /> : <Volume2 size={18} />}
          </button>
        </div>

        {/* Interactive Temporal Similarity Heatmap aligned directly beneath seek bar */}
        <div className="heatmap-container">
          <div className="heatmap-legend">
            <span>Temporal Similarity Heatmap (click or drag to jump)</span>
            <span className="legend-items">
              <i className="dot-smooth" /> Smoothed Curve
              <i className="dot-peak" /> Highlight Cluster
              <i className="dot-playhead" /> Playhead
            </span>
          </div>
          <TemporalHeatmapCanvas
            timeline={searchResult?.timeline ?? []}
            highlights={searchResult?.highlights ?? []}
            durationSec={effectiveDuration}
            currentTime={currentTime}
            showRawOverlay={showRawOverlay}
            onSeek={(ts) => seekToTime(ts, false)}
          />
        </div>
      </div>

      {/* Top Highlight Clusters */}
      {searchResult && searchResult.highlights.length > 0 && (
        <div className="highlights-section">
          <h3>Top Highlight Clusters ({searchResult.highlights.length})</h3>
          <div className="highlights-grid">
            {searchResult.highlights.map((item, idx) => (
              <button
                key={`${item.start_time}-${item.end_time}-${idx}`}
                type="button"
                className="highlight-card"
                onClick={() => seekToTime(item.start_time, true)}
              >
                <div className="highlight-rank">#{idx + 1}</div>
                <div className="highlight-body">
                  <div className="highlight-range">
                    {formatTimestamp(item.start_time)} &ndash; {formatTimestamp(item.end_time)}
                  </div>
                  <div className="highlight-meta">
                    Peak @ {formatTimestamp(item.peak_time)} &middot; Score{" "}
                    {formatScorePercent(item.peak_score)}
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
};
