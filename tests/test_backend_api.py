"""Integration tests for FastAPI chunked upload, Range streaming, and Vision RAG search."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.main import app
from backend.app.vector_store import ScoredFramePoint


class FakeTextEncoder:
    async def encode_query(self, query: str) -> np.ndarray:
        vec = np.ones(512, dtype=np.float32)
        return vec / np.linalg.norm(vec)

    def shutdown(self) -> None:
        return None


class FakeAsyncQdrant:
    def __init__(self, points: List[ScoredFramePoint]) -> None:
        self._points = points

    async def get_collections(self) -> object:
        return []

    async def delete(self, **_: object) -> None:
        return None

    async def close(self) -> None:
        return None


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    test_settings = Settings(
        upload_dir=tmp_path / "uploads",
        video_dir=tmp_path / "videos",
        max_chunk_size_bytes=1024 * 1024,
    )
    test_settings.ensure_directories()

    monkeypatch.setattr("backend.app.main.get_settings", lambda: test_settings)

    fake_task = MagicMock()
    fake_task.id = "celery-task-123"
    monkeypatch.setattr("backend.app.main.process_video_task.delay", lambda **_: fake_task)

    with TestClient(app) as client:
        app.state.settings = test_settings
        app.state.text_encoder = FakeTextEncoder()
        yield client


def test_chunked_upload_reassembly_and_range_streaming(isolated_client: TestClient) -> None:
    payload = b"0123456789" * 100  # 1,000 bytes
    split_idx = 450
    part0 = payload[:split_idx]
    part1 = payload[split_idx:]
    upload_id = "up_testsession01"

    for idx, part in enumerate((part0, part1)):
        digest = hashlib.sha256(part).hexdigest()
        resp = isolated_client.post(
            "/upload/chunk",
            data={
                "upload_id": upload_id,
                "chunk_index": str(idx),
                "total_chunks": "2",
                "chunk_sha256": digest,
            },
            files={"chunk": (f"part_{idx}", part, "application/octet-stream")},
        )
        assert resp.status_code == 200
        assert resp.json()["bytes_received"] == len(part)

    complete_resp = isolated_client.post(
        "/upload/complete",
        json={
            "upload_id": upload_id,
            "filename": "highway_chase.mp4",
            "total_chunks": 2,
            "file_size": len(payload),
            "sample_fps": 1.0,
            "batch_size": 32,
        },
    )
    assert complete_resp.status_code == 202
    data = complete_resp.json()
    assert data["task_id"] == "celery-task-123"
    video_id = data["video_id"]

    # Verify video appears in library
    list_resp = isolated_client.get("/videos")
    assert list_resp.status_code == 200
    assert len(list_resp.json()["videos"]) == 1

    # Verify HTTP 206 Partial Content byte-range streaming
    range_resp = isolated_client.get(
        f"/videos/{video_id}/stream",
        headers={"Range": "bytes=10-29"},
    )
    assert range_resp.status_code == 206
    assert range_resp.headers["Content-Range"] == f"bytes 10-29/{len(payload)}"
    assert range_resp.content == payload[10:30]


def test_chunk_checksum_mismatch_is_rejected(isolated_client: TestClient) -> None:
    resp = isolated_client.post(
        "/upload/chunk",
        data={
            "upload_id": "up_badchecksum01",
            "chunk_index": "0",
            "total_chunks": "1",
            "chunk_sha256": "0" * 64,
        },
        files={"chunk": ("part_0", b"hello world", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "checksum mismatch" in resp.json()["detail"].lower()


def test_search_endpoint_applies_smoothing_and_returns_highlights(
    isolated_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Upload a tiny 1-chunk video first
    video_bytes = b"ftypmp42" * 20
    isolated_client.post(
        "/upload/chunk",
        data={"upload_id": "up_searchtest01", "chunk_index": "0", "total_chunks": "1"},
        files={"chunk": ("clip.mp4", video_bytes, "application/octet-stream")},
    )
    complete = isolated_client.post(
        "/upload/complete",
        json={
            "upload_id": "up_searchtest01",
            "filename": "clip.mp4",
            "total_chunks": 1,
            "file_size": len(video_bytes),
        },
    ).json()
    video_id = complete["video_id"]

    mock_points = [
        ScoredFramePoint(frame_index=i * 30, timestamp=float(i), score=s)
        for i, s in enumerate([0.1, 0.12, 0.15, 0.52, 0.58, 0.55, 0.14, 0.11])
    ]

    async def fake_query_timeline(**_: object) -> List[ScoredFramePoint]:
        return mock_points

    monkeypatch.setattr("backend.app.main.query_video_timeline", fake_query_timeline)

    search_resp = isolated_client.post(
        "/search",
        json={
            "video_id": video_id,
            "query": "a red car speeding down a highway",
            "smoothing_method": "savgol",
            "smoothing_window": 5,
            "top_k": 3,
        },
    )
    assert search_resp.status_code == 200
    payload = search_resp.json()
    assert payload["total_points"] == 8
    assert len(payload["timeline"]) == 8
    assert len(payload["highlights"]) >= 1
    assert payload["highlights"][0]["start_time"] <= 4.0
    assert payload["highlights"][0]["end_time"] >= 5.0
