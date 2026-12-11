"""Streaming chunk storage, atomic reassembly, metadata persistence, and HTTP Range streaming.

Architectural Notes:
- Multi-GB Video Reassembly: Reassembling 5MB parts via `file.read()` would spike
  process memory. Instead, we stream each chunk sequentially through a fixed 8 MiB
  kernel copy buffer (`shutil.copyfileobj(..., length=8*1024*1024)`), keeping RAM O(1).
- Atomic Writes: Both chunk parts and metadata JSON sidecars write to `.tmp` and
  `os.replace()` into place so readers never observe half-written files.
- HTTP Range Requests: HTML5 `<video>` scrubbing jumps immediately to arbitrary byte
  offsets using `Range: bytes=start-end`. Serving `206 Partial Content` via an async
  chunk iterator avoids buffering multi-GB videos in Uvicorn's response memory.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional, Tuple

from backend.app.schemas import VideoRecord, VideoStatusEnum

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
REASSEMBLY_BUFFER_BYTES = 8 * 1024 * 1024  # 8 MiB streaming copy buffer
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB HTTP Range response chunks


def validate_safe_id(identifier: str, label: str = "id") -> str:
    """Prevent path traversal by enforcing strict alphanumeric/hyphen/underscore IDs."""
    if not SAFE_ID_RE.match(identifier):
        raise ValueError(f"Invalid {label}: must match ^[a-zA-Z0-9_-]{{4,64}}$")
    return identifier


def sanitize_video_extension(filename: str) -> str:
    """Validate and normalize video file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise ValueError(f"Unsupported video extension {ext!r}. Allowed: {allowed}")
    return ext


def detect_content_type(filename: str) -> str:
    """Infer MIME type for video streaming headers."""
    ext = Path(filename).suffix.lower()
    explicit = {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def write_chunk_part(
    upload_dir: Path,
    upload_id: str,
    chunk_index: int,
    total_chunks: int,
    payload: bytes,
    expected_sha256: Optional[str] = None,
) -> str:
    """Validate and atomically persist a single upload chunk on disk."""
    validate_safe_id(upload_id, "upload_id")
    if chunk_index < 0 or chunk_index >= total_chunks:
        raise ValueError(f"chunk_index {chunk_index} out of bounds [0, {total_chunks - 1}]")
    if not payload:
        raise ValueError("Chunk payload cannot be empty")

    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if expected_sha256 and actual_sha256.lower() != expected_sha256.strip().lower():
        raise ValueError(
            f"Chunk {chunk_index} checksum mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    chunk_folder = upload_dir / upload_id
    chunk_folder.mkdir(parents=True, exist_ok=True)
    target_path = chunk_folder / f"chunk_{chunk_index:06d}.part"
    tmp_path = chunk_folder / f"chunk_{chunk_index:06d}.part.tmp"

    with open(tmp_path, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, target_path)
    return actual_sha256


def verify_and_assemble_chunks(
    upload_dir: Path,
    video_dir: Path,
    upload_id: str,
    video_id: str,
    filename: str,
    total_chunks: int,
    expected_file_size: int,
) -> Path:
    """Verify all chunks exist without gaps and stream-reassemble into final video file."""
    validate_safe_id(upload_id, "upload_id")
    validate_safe_id(video_id, "video_id")
    ext = sanitize_video_extension(filename)

    chunk_folder = upload_dir / upload_id
    if not chunk_folder.is_dir():
        raise FileNotFoundError(f"Upload session not found for upload_id={upload_id!r}")

    chunk_paths: List[Path] = []
    missing_indices: List[int] = []
    observed_size = 0

    for idx in range(total_chunks):
        part_path = chunk_folder / f"chunk_{idx:06d}.part"
        if not part_path.is_file():
            missing_indices.append(idx)
        else:
            observed_size += part_path.stat().st_size
            chunk_paths.append(part_path)

    if missing_indices:
        preview = missing_indices[:10]
        raise ValueError(
            f"Missing {len(missing_indices)} chunk(s) before assembly (first indices: {preview})"
        )

    if observed_size != expected_file_size:
        raise ValueError(
            f"Assembled byte size mismatch: expected {expected_file_size}, observed {observed_size}"
        )

    video_dir.mkdir(parents=True, exist_ok=True)
    final_path = video_dir / f"{video_id}{ext}"
    tmp_final_path = video_dir / f"{video_id}{ext}.assembling"

    try:
        with open(tmp_final_path, "wb") as out_file:
            for part_path in chunk_paths:
                with open(part_path, "rb") as part_file:
                    shutil.copyfileobj(part_file, out_file, length=REASSEMBLY_BUFFER_BYTES)
            out_file.flush()
            os.fsync(out_file.fileno())
        os.replace(tmp_final_path, final_path)
    except Exception:
        if tmp_final_path.exists():
            tmp_final_path.unlink(missing_ok=True)
        raise

    # Clean up temporary chunk directory after successful atomic rename
    shutil.rmtree(chunk_folder, ignore_errors=True)
    return final_path


def _meta_path(video_dir: Path, video_id: str) -> Path:
    validate_safe_id(video_id, "video_id")
    return video_dir / f"{video_id}.meta.json"


def save_video_record(video_dir: Path, record: VideoRecord) -> None:
    """Persist video metadata atomically to disk."""
    video_dir.mkdir(parents=True, exist_ok=True)
    meta_file = _meta_path(video_dir, record.video_id)
    tmp_file = video_dir / f"{record.video_id}.meta.json.tmp"
    payload = record.model_dump(mode="json")
    with open(tmp_file, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_file, meta_file)


def load_video_record(video_dir: Path, video_id: str) -> Optional[VideoRecord]:
    """Load video metadata record if it exists."""
    meta_file = _meta_path(video_dir, video_id)
    if not meta_file.is_file():
        return None
    with open(meta_file, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return VideoRecord.model_validate(data)


def update_video_record(
    video_dir: Path,
    video_id: str,
    **updates: object,
) -> Optional[VideoRecord]:
    """Patch fields on an existing VideoRecord and persist atomically."""
    record = load_video_record(video_dir, video_id)
    if record is None:
        return None
    updates["updated_at"] = datetime.now(timezone.utc)
    updated = record.model_copy(update=updates)
    save_video_record(video_dir, updated)
    return updated


def list_video_records(video_dir: Path) -> List[VideoRecord]:
    """List all video records ordered newest-first."""
    if not video_dir.is_dir():
        return []
    records: List[VideoRecord] = []
    for meta_file in video_dir.glob("*.meta.json"):
        try:
            with open(meta_file, "r", encoding="utf-8") as handle:
                records.append(VideoRecord.model_validate(json.load(handle)))
        except Exception:
            continue
    records.sort(key=lambda r: r.created_at, reverse=True)
    return records


def resolve_video_file_path(video_dir: Path, video_id: str) -> Optional[Path]:
    """Locate the stored video binary matching `video_id`."""
    validate_safe_id(video_id, "video_id")
    record = load_video_record(video_dir, video_id)
    if record is not None:
        ext = Path(record.filename).suffix.lower()
        candidate = video_dir / f"{video_id}{ext}"
        if candidate.is_file():
            return candidate
    for ext in ALLOWED_VIDEO_EXTENSIONS:
        candidate = video_dir / f"{video_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def delete_video_files(video_dir: Path, video_id: str) -> bool:
    """Remove video file and metadata sidecar from disk."""
    validate_safe_id(video_id, "video_id")
    removed = False
    video_path = resolve_video_file_path(video_dir, video_id)
    if video_path and video_path.exists():
        video_path.unlink(missing_ok=True)
        removed = True
    meta_file = _meta_path(video_dir, video_id)
    if meta_file.exists():
        meta_file.unlink(missing_ok=True)
        removed = True
    return removed


def parse_range_header(range_header: Optional[str], file_size: int) -> Optional[Tuple[int, int]]:
    """Parse HTTP `Range: bytes=start-end` header into inclusive `(start, end)` offsets."""
    if not range_header or file_size <= 0:
        return None
    match = re.match(r"^\s*bytes=(\d*)-(\d*)\s*$", range_header)
    if not match:
        raise ValueError(f"Malformed Range header: {range_header!r}")

    start_str, end_str = match.group(1), match.group(2)
    if not start_str and not end_str:
        raise ValueError(f"Empty Range specification: {range_header!r}")

    if start_str and end_str:
        start = int(start_str)
        end = min(int(end_str), file_size - 1)
    elif start_str:
        start = int(start_str)
        end = file_size - 1
    else:
        suffix_len = int(end_str)
        start = max(0, file_size - suffix_len)
        end = file_size - 1

    if start < 0 or start > end or start >= file_size:
        raise IndexError(f"Requested byte range {start}-{end} out of bounds for size {file_size}")
    return start, end


async def iter_file_range(
    file_path: Path,
    start: int,
    end: int,
    chunk_size: int = STREAM_CHUNK_BYTES,
) -> AsyncIterator[bytes]:
    """Stream a byte range asynchronously in fixed-size chunks."""
    import anyio

    remaining = (end - start) + 1
    with open(file_path, "rb") as handle:
        handle.seek(start)
        while remaining > 0:
            read_len = min(chunk_size, remaining)
            data = await anyio.to_thread.run_sync(handle.read, read_len)
            if not data:
                break
            remaining -= len(data)
            yield data


def make_new_video_record(
    video_id: str,
    filename: str,
    file_size: int,
    task_id: str,
    sample_fps: float,
) -> VideoRecord:
    """Create initial VideoRecord immediately after chunk reassembly."""
    now = datetime.now(timezone.utc)
    return VideoRecord(
        video_id=video_id,
        filename=filename,
        file_size=file_size,
        content_type=detect_content_type(filename),
        status=VideoStatusEnum.INDEXING,
        task_id=task_id,
        sample_fps=sample_fps,
        created_at=now,
        updated_at=now,
        stream_url=f"/videos/{video_id}/stream",
    )
