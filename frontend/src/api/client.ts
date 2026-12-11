import type {
  ChunkUploadProgress,
  ChunkUploadResponse,
  CompleteUploadRequest,
  CompleteUploadResponse,
  HealthResponse,
  SearchRequest,
  SearchResponse,
  TaskStatusResponse,
  VideoListResponse,
} from "../types/api";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export const CHUNK_SIZE_BYTES = 5 * 1024 * 1024; // 5 MiB binary slices
const MAX_CONCURRENT_CHUNKS = 3;
const MAX_CHUNK_RETRIES = 3;

export function buildApiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: string };
    if (data?.detail) {
      return data.detail;
    }
  } catch {
    // Ignore non-JSON error body
  }
  return `HTTP ${response.status} ${response.statusText}`;
}

async function computeSha256Hex(blob: Blob): Promise<string | null> {
  if (!globalThis.crypto?.subtle) {
    return null;
  }
  const buffer = await blob.arrayBuffer();
  const digest = await globalThis.crypto.subtle.digest("SHA-256", buffer);
  const bytes = new Uint8Array(digest);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    throw new DOMException("Upload aborted", "AbortError");
  }
  await new Promise<void>((resolve, reject) => {
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      window.clearTimeout(timer);
      reject(new DOMException("Upload aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function uploadSingleChunkWithRetry(
  file: File,
  uploadId: string,
  chunkIndex: number,
  totalChunks: number,
  signal?: AbortSignal,
): Promise<ChunkUploadResponse> {
  const start = chunkIndex * CHUNK_SIZE_BYTES;
  const end = Math.min(file.size, start + CHUNK_SIZE_BYTES);
  const slice = file.slice(start, end);
  const sha256 = await computeSha256Hex(slice);

  let lastError: Error | null = null;

  for (let attempt = 0; attempt <= MAX_CHUNK_RETRIES; attempt++) {
    if (signal?.aborted) {
      throw new DOMException("Upload aborted", "AbortError");
    }

    try {
      const formData = new FormData();
      formData.append("upload_id", uploadId);
      formData.append("chunk_index", String(chunkIndex));
      formData.append("total_chunks", String(totalChunks));
      if (sha256) {
        formData.append("chunk_sha256", sha256);
      }
      formData.append("chunk", slice, `${uploadId}_chunk_${chunkIndex}.part`);

      const response = await fetch(buildApiUrl("/upload/chunk"), {
        method: "POST",
        body: formData,
        signal,
      });

      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }

      return (await response.json()) as ChunkUploadResponse;
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        throw err;
      }
      lastError = err instanceof Error ? err : new Error("Chunk upload failed");
      if (attempt < MAX_CHUNK_RETRIES) {
        const backoffMs = 400 * 2 ** attempt;
        await sleepWithAbort(backoffMs, signal);
      }
    }
  }

  throw lastError ?? new Error(`Failed uploading chunk ${chunkIndex}`);
}

export interface ChunkedUploadOptions {
  file: File;
  sampleFps: number;
  batchSize: number;
  onProgress: (progress: ChunkUploadProgress) => void;
  signal?: AbortSignal;
}

/**
 * Split a multi-GB video file into 5 MiB Blob slices and upload them through a
 * controlled concurrency pool (max 3 concurrent requests) with per-chunk retries.
 */
export async function uploadFileInChunks(
  options: ChunkedUploadOptions,
): Promise<CompleteUploadResponse> {
  const { file, sampleFps, batchSize, onProgress, signal } = options;
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE_BYTES));
  const uploadId = `up_${crypto.randomUUID().replace(/-/g, "").slice(0, 20)}`;

  let nextIndex = 0;
  let chunksCompleted = 0;
  let bytesUploaded = 0;

  onProgress({
    uploadId,
    chunksCompleted: 0,
    totalChunks,
    bytesUploaded: 0,
    totalBytes: file.size,
    percent: 0,
  });

  const worker = async (): Promise<void> => {
    while (true) {
      if (signal?.aborted) {
        throw new DOMException("Upload aborted", "AbortError");
      }
      const currentIndex = nextIndex;
      if (currentIndex >= totalChunks) {
        return;
      }
      nextIndex += 1;

      const result = await uploadSingleChunkWithRetry(
        file,
        uploadId,
        currentIndex,
        totalChunks,
        signal,
      );

      chunksCompleted += 1;
      bytesUploaded += result.bytes_received;
      const percent = Math.min(100, (bytesUploaded / Math.max(1, file.size)) * 100);
      onProgress({
        uploadId,
        chunksCompleted,
        totalChunks,
        bytesUploaded,
        totalBytes: file.size,
        percent,
      });
    }
  };

  const poolSize = Math.min(MAX_CONCURRENT_CHUNKS, totalChunks);
  await Promise.all(Array.from({ length: poolSize }, () => worker()));

  const completePayload: CompleteUploadRequest = {
    upload_id: uploadId,
    filename: file.name,
    total_chunks: totalChunks,
    file_size: file.size,
    sample_fps: sampleFps,
    batch_size: batchSize,
  };

  const completeResp = await fetch(buildApiUrl("/upload/complete"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(completePayload),
    signal,
  });

  if (!completeResp.ok) {
    throw new Error(await parseErrorDetail(completeResp));
  }

  return (await completeResp.json()) as CompleteUploadResponse;
}

export async function fetchTaskStatus(taskId: string): Promise<TaskStatusResponse> {
  const response = await fetch(buildApiUrl(`/tasks/${encodeURIComponent(taskId)}`));
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as TaskStatusResponse;
}

export async function fetchVideos(): Promise<VideoListResponse> {
  const response = await fetch(buildApiUrl("/videos"));
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as VideoListResponse;
}

export async function deleteVideo(videoId: string): Promise<void> {
  const response = await fetch(buildApiUrl(`/videos/${encodeURIComponent(videoId)}`), {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
}

export async function searchVideoTimeline(payload: SearchRequest): Promise<SearchResponse> {
  const response = await fetch(buildApiUrl("/search"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as SearchResponse;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch(buildApiUrl("/health"));
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as HealthResponse;
}
