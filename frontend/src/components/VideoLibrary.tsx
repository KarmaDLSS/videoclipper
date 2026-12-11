import React from "react";
import { CheckCircle2, Clock, Film, Trash2, XCircle } from "lucide-react";
import type { VideoRecord } from "../types/api";
import { formatBytes, formatTimestamp } from "../utils/format";

interface VideoLibraryProps {
  videos: VideoRecord[];
  selectedVideoId: string | null;
  onSelect: (video: VideoRecord) => void;
  onDelete: (videoId: string) => void;
}

export const VideoLibrary: React.FC<VideoLibraryProps> = ({
  videos,
  selectedVideoId,
  onSelect,
  onDelete,
}) => {
  return (
    <section className="panel library-panel">
      <div className="panel-header">
        <div>
          <h2>Indexed Video Library</h2>
          <p className="muted">{videos.length} uploaded asset(s)</p>
        </div>
      </div>

      {videos.length === 0 ? (
        <p className="muted">No videos uploaded yet. Upload a clip above to begin indexing.</p>
      ) : (
        <div className="library-list">
          {videos.map((vid) => {
            const isSelected = vid.video_id === selectedVideoId;
            return (
              <div
                key={vid.video_id}
                className={`library-item ${isSelected ? "library-item-active" : ""}`}
                onClick={() => onSelect(vid)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    onSelect(vid);
                  }
                }}
              >
                <div className="library-item-main">
                  <div className="library-title">
                    <Film size={15} />
                    <span>{vid.filename}</span>
                  </div>
                  <div className="library-meta">
                    <span>{formatBytes(vid.file_size)}</span>
                    <span>&middot;</span>
                    <span>{vid.duration_sec > 0 ? formatTimestamp(vid.duration_sec) : "--:--"}</span>
                    <span>&middot;</span>
                    <span>{vid.indexed_frames} frames</span>
                  </div>
                </div>

                <div className="library-item-actions">
                  <span className={`badge badge-${vid.status}`}>
                    {vid.status === "ready" && <CheckCircle2 size={12} />}
                    {vid.status === "indexing" && <Clock size={12} />}
                    {vid.status === "failed" && <XCircle size={12} />}
                    {vid.status}
                  </span>
                  <button
                    type="button"
                    className="icon-btn icon-btn-subtle"
                    title="Delete video and vectors"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(vid.video_id);
                    }}
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
