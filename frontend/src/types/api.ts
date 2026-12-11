export type TaskStatus = "PENDING" | "PROCESSING" | "COMPLETED" | "FAILED";

export type VideoStatus = "indexing" | "ready" | "failed";

export type SmoothingMethod = "savgol" | "moving_avg";

export interface ChunkUploadResponse {
  upload_id: string;
  chunk_index: number;
  total_chunks: number;
  bytes_received: number;
  sha256: string;
}

export interface CompleteUploadRequest {
  upload_id: string;
  filename: string;
  total_chunks: number;
  file_size: number;
  sample_fps: number;
  batch_size: number;
}

export interface CompleteUploadResponse {
  video_id: string;
  task_id: string;
  status: TaskStatus;
  filename: string;
  file_size: number;
  stream_url: string;
}

export interface TaskStatusResponse {
  task_id: string;
  video_id: string | null;
  status: TaskStatus;
  stage: string;
  progress: number;
  frames_processed: number;
  total_frames: number;
  duration_sec: number;
  error: string | null;
}

export interface VideoRecord {
  video_id: string;
  filename: string;
  file_size: number;
  content_type: string;
  status: VideoStatus;
  task_id: string | null;
  duration_sec: number;
  fps: number;
  width: number;
  height: number;
  indexed_frames: number;
  sample_fps: number;
  created_at: string;
  updated_at: string;
  stream_url: string;
  error: string | null;
}

export interface VideoListResponse {
  videos: VideoRecord[];
}

export interface SearchRequest {
  video_id: string;
  query: string;
  smoothing_method: SmoothingMethod;
  smoothing_window: number;
  top_k: number;
  threshold?: number | null;
  merge_gap_sec?: number;
}

export interface TimelinePoint {
  timestamp: number;
  frame_index: number;
  raw_score: number;
  smoothed_score: number;
}

export interface HighlightInterval {
  start_time: number;
  end_time: number;
  peak_time: number;
  peak_score: number;
  mean_score: number;
}

export interface SearchLatencyMetrics {
  text_encode_ms: number;
  vector_query_ms: number;
  smoothing_ms: number;
  total_ms: number;
}

export interface SearchResponse {
  video_id: string;
  query: string;
  duration_sec: number;
  total_points: number;
  timeline: TimelinePoint[];
  highlights: HighlightInterval[];
  latency: SearchLatencyMetrics;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  redis_ok: boolean;
  qdrant_ok: boolean;
  collection_name: string;
}

export interface ChunkUploadProgress {
  uploadId: string;
  chunksCompleted: number;
  totalChunks: number;
  bytesUploaded: number;
  totalBytes: number;
  percent: number;
}
