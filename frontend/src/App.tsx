import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Activity, Cpu, Database } from "lucide-react";
import { deleteVideo, fetchHealth, fetchVideos } from "./api/client";
import { VideoLibrary } from "./components/VideoLibrary";
import { VideoSearchPlayer } from "./components/VideoSearchPlayer";
import { VideoUploader } from "./components/VideoUploader";
import type { HealthResponse, VideoRecord } from "./types/api";

export const App: React.FC = () => {
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [selectedVideoId, setSelectedVideoId] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const refreshLibrary = useCallback(async (preferVideoId?: string): Promise<void> => {
    try {
      const response = await fetchVideos();
      setVideos(response.videos);
      setSelectedVideoId((current) => {
        if (preferVideoId && response.videos.some((v) => v.video_id === preferVideoId)) {
          return preferVideoId;
        }
        if (current && response.videos.some((v) => v.video_id === current)) {
          return current;
        }
        return response.videos[0]?.video_id ?? null;
      });
    } catch {
      // Backend might still be booting during local dev
    }
  }, []);

  const refreshHealth = useCallback(async (): Promise<void> => {
    try {
      const status = await fetchHealth();
      setHealth(status);
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void refreshLibrary();
    void refreshHealth();
    const timer = window.setInterval(() => {
      void refreshHealth();
    }, 15_000);
    return () => window.clearInterval(timer);
  }, [refreshLibrary, refreshHealth]);

  const selectedVideo = useMemo(
    () => videos.find((v) => v.video_id === selectedVideoId) ?? null,
    [videos, selectedVideoId],
  );

  const handleVideoReady = useCallback(
    (videoId: string) => {
      void refreshLibrary(videoId);
    },
    [refreshLibrary],
  );

  const handleDeleteVideo = async (videoId: string): Promise<void> => {
    try {
      await deleteVideo(videoId);
      await refreshLibrary();
    } catch {
      // Ignore transient errors
    }
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <div className="brand-mark">VR</div>
          <div>
            <h1>VisionRAG Video Search Engine</h1>
            <p>Distributed Chunked Ingestion &middot; Batched CLIP &middot; Temporal Heatmap</p>
          </div>
        </div>

        <div className="infra-status">
          <span className={`status-pill ${health?.redis_ok ? "pill-ok" : "pill-warn"}`}>
            <Cpu size={14} /> Redis {health?.redis_ok ? "Connected" : "Offline"}
          </span>
          <span className={`status-pill ${health?.qdrant_ok ? "pill-ok" : "pill-warn"}`}>
            <Database size={14} /> Qdrant {health?.qdrant_ok ? "Connected" : "Offline"}
          </span>
          <span className={`status-pill ${health?.status === "ok" ? "pill-ok" : "pill-warn"}`}>
            <Activity size={14} /> API {health ? health.status.toUpperCase() : "UNREACHABLE"}
          </span>
        </div>
      </header>

      <main className="workspace-grid">
        <div className="left-column">
          <VideoUploader
            onVideoReady={handleVideoReady}
            onUploadStarted={() => void refreshLibrary()}
          />
          <VideoLibrary
            videos={videos}
            selectedVideoId={selectedVideoId}
            onSelect={(vid) => setSelectedVideoId(vid.video_id)}
            onDelete={(vidId) => void handleDeleteVideo(vidId)}
          />
        </div>

        <div className="right-column">
          <VideoSearchPlayer video={selectedVideo} />
        </div>
      </main>
    </div>
  );
};

export default App;
