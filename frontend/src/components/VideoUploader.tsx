import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, FileVideo, Loader2, UploadCloud, XCircle } from "lucide-react";
import { fetchTaskStatus, uploadFileInChunks } from "../api/client";
import type { ChunkUploadProgress, TaskStatusResponse } from "../types/api";
import { formatBytes } from "../utils/format";

interface VideoUploaderProps {
  onVideoReady: (videoId: string) => void;
  onUploadStarted?: () => void;
}

export const VideoUploader: React.FC<VideoUploaderProps> = ({
  onVideoReady,
  onUploadStarted,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [sampleFps, setSampleFps] = useState<number>(1.0);
  const [batchSize, setBatchSize] = useState<number>(32);
  const [isDragging, setIsDragging] = useState(false);

  const [uploadProgress, setUploadProgress] = useState<ChunkUploadProgress | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [activeTaskId, setActiveTaskId] = useState<string | null>(null);
  const [activeVideoId, setActiveVideoId] = useState<string | null>(null);
  const [taskStatus, setTaskStatus] = useState<TaskStatusResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Poll `/tasks/{task_id}` while the Celery worker extracts frames & embeds into Qdrant
  useEffect(() => {
    if (!activeTaskId) {
      return;
    }

    let cancelled = false;
    let timerId: number | null = null;

    const poll = async (): Promise<void> => {
      try {
        const status = await fetchTaskStatus(activeTaskId);
        if (cancelled) {
          return;
        }
        setTaskStatus(status);

        if (status.status === "COMPLETED") {
          const targetVideoId = status.video_id ?? activeVideoId;
          setActiveTaskId(null);
          if (targetVideoId) {
            onVideoReady(targetVideoId);
          }
          return;
        }

        if (status.status === "FAILED") {
          setErrorMessage(status.error ?? "Background indexing failed.");
          setActiveTaskId(null);
          return;
        }

        timerId = window.setTimeout(() => {
          void poll();
        }, 1000);
      } catch (err) {
        if (!cancelled) {
          setErrorMessage(err instanceof Error ? err.message : "Failed polling task status");
          timerId = window.setTimeout(() => {
            void poll();
          }, 2000);
        }
      }
    };

    void poll();

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
    };
  }, [activeTaskId, activeVideoId, onVideoReady]);

  const handleFileSelected = (file: File | null): void => {
    if (!file) {
      return;
    }
    setSelectedFile(file);
    setErrorMessage(null);
    setTaskStatus(null);
    setUploadProgress(null);
  };

  const startUploadAndIndex = async (): Promise<void> => {
    if (!selectedFile || isUploading) {
      return;
    }

    const controller = new AbortController();
    abortControllerRef.current = controller;
    setIsUploading(true);
    setErrorMessage(null);
    setTaskStatus(null);
    onUploadStarted?.();

    try {
      const result = await uploadFileInChunks({
        file: selectedFile,
        sampleFps,
        batchSize,
        onProgress: setUploadProgress,
        signal: controller.signal,
      });

      setActiveVideoId(result.video_id);
      setActiveTaskId(result.task_id);
      setTaskStatus({
        task_id: result.task_id,
        video_id: result.video_id,
        status: result.status,
        stage: "Queued for ML worker",
        progress: 0,
        frames_processed: 0,
        total_frames: 0,
        duration_sec: 0,
        error: null,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setErrorMessage("Upload cancelled.");
      } else {
        setErrorMessage(err instanceof Error ? err.message : "Chunked upload failed.");
      }
    } finally {
      setIsUploading(false);
      abortControllerRef.current = null;
    }
  };

  const cancelUpload = (): void => {
    abortControllerRef.current?.abort();
  };

  return (
    <section className="panel uploader-panel">
      <div className="panel-header">
        <div>
          <h2>1. Distributed Video Ingestion</h2>
          <p className="muted">
            Splits large videos into 5 MiB chunks (3 concurrent workers) &rarr; Celery + CLIP + Qdrant
          </p>
        </div>
      </div>

      <div
        className={`dropzone ${isDragging ? "dropzone-active" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          const dropped = e.dataTransfer.files?.[0] ?? null;
          handleFileSelected(dropped);
        }}
        onClick={() => fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            fileInputRef.current?.click();
          }
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".mp4,.mov,.mkv,.webm,.avi,.m4v,video/*"
          className="hidden-input"
          onChange={(e) => handleFileSelected(e.target.files?.[0] ?? null)}
        />
        <UploadCloud className="dropzone-icon" size={28} />
        {selectedFile ? (
          <div className="selected-file-info">
            <span className="file-name">
              <FileVideo size={16} /> {selectedFile.name}
            </span>
            <span className="muted">{formatBytes(selectedFile.size)}</span>
          </div>
        ) : (
          <div>
            <strong>Drop a video file here or click to browse</strong>
            <p className="muted">Supports multi-GB MP4, MOV, MKV, WebM, AVI</p>
          </div>
        )}
      </div>

      <div className="uploader-controls">
        <label className="control-field">
          <span>Sampling Rate (FPS)</span>
          <select
            value={sampleFps}
            onChange={(e) => setSampleFps(Number(e.target.value))}
            disabled={isUploading || Boolean(activeTaskId)}
          >
            <option value={0.5}>0.5 FPS (1 frame / 2s)</option>
            <option value={1}>1.0 FPS (Default)</option>
            <option value={2}>2.0 FPS (High Density)</option>
          </select>
        </label>

        <label className="control-field">
          <span>CLIP Micro-Batch</span>
          <select
            value={batchSize}
            onChange={(e) => setBatchSize(Number(e.target.value))}
            disabled={isUploading || Boolean(activeTaskId)}
          >
            <option value={16}>16 frames / batch</option>
            <option value={32}>32 frames / batch (Recommended)</option>
            <option value={64}>64 frames / batch</option>
          </select>
        </label>

        <div className="control-actions">
          {isUploading ? (
            <button type="button" className="btn btn-danger" onClick={cancelUpload}>
              <XCircle size={16} /> Cancel Upload
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary"
              disabled={!selectedFile || Boolean(activeTaskId)}
              onClick={() => void startUploadAndIndex()}
            >
              <UploadCloud size={16} /> Upload &amp; Index
            </button>
          )}
        </div>
      </div>

      {uploadProgress && (
        <div className="progress-card">
          <div className="progress-row">
            <span>
              Uploading chunks ({uploadProgress.chunksCompleted}/{uploadProgress.totalChunks})
            </span>
            <span>
              {formatBytes(uploadProgress.bytesUploaded)} / {formatBytes(uploadProgress.totalBytes)} (
              {uploadProgress.percent.toFixed(1)}%)
            </span>
          </div>
          <div className="progress-track">
            <div
              className="progress-fill progress-upload"
              style={{ width: `${uploadProgress.percent}%` }}
            />
          </div>
        </div>
      )}

      {taskStatus && (
        <div className="progress-card">
          <div className="progress-row">
            <span className="status-label">
              {taskStatus.status === "COMPLETED" ? (
                <CheckCircle2 size={16} className="text-success" />
              ) : taskStatus.status === "FAILED" ? (
                <XCircle size={16} className="text-danger" />
              ) : (
                <Loader2 size={16} className="spin text-accent" />
              )}
              {taskStatus.stage}
            </span>
            <span>
              {taskStatus.total_frames > 0
                ? `${taskStatus.frames_processed}/${taskStatus.total_frames} frames`
                : `${taskStatus.progress.toFixed(0)}%`}
            </span>
          </div>
          <div className="progress-track">
            <div
              className={`progress-fill ${
                taskStatus.status === "COMPLETED" ? "progress-done" : "progress-ml"
              }`}
              style={{ width: `${taskStatus.progress}%` }}
            />
          </div>
        </div>
      )}

      {errorMessage && <div className="alert-error">{errorMessage}</div>}
    </section>
  );
};
