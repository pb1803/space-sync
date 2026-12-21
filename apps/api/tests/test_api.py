import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app import main

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "test.sqlite3"))
    monkeypatch.setattr(main, "ASSETS_ROOT", tmp_path / "uploads")


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_room_create_update_delete():
    data = {"name": "Bedroom", "width": 4, "length": 5, "height": 3}
    created = client.post("/rooms", json=data)
    assert created.status_code == 201
    room = created.json()
    assert client.get(f"/rooms/{room['id']}").json() == room
    assert len(client.get("/rooms").json()) == 1
    data["items"] = [{"id": "a", "kind": "sofa", "position": [0, 0, 0], "rotation": 0.2}]
    updated = client.put(f"/rooms/{room['id']}", json=data)
    assert updated.status_code == 200
    assert len(updated.json()["items"]) == 1
    assert client.delete(f"/rooms/{room['id']}").status_code == 204
    assert client.get(f"/rooms/{room['id']}").status_code == 404


def test_invalid_room():
    assert client.post("/rooms", json={"name": "Invalid", "width": -1, "length": 5, "height": 3}).status_code == 422
    assert client.put("/rooms/00000000-0000-0000-0000-000000000001", json={
        "name": "Missing", "width": 4, "length": 5, "height": 3
    }).status_code == 404


def _jpeg(width=640, height=480):
    rng = np.random.default_rng(42)
    image = rng.integers(35, 215, (height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_photo_capture_and_preview():
    response = client.post("/captures", files=[
        ("files", ("room1.jpg", io.BytesIO(_jpeg()), "image/jpeg")),
        ("files", ("room2.jpg", io.BytesIO(_jpeg()), "image/jpeg")),
    ])
    assert response.status_code == 201, response.text
    capture = response.json()
    assert capture["source_type"] == "photos"
    assert capture["frame_count"] == 2
    assert capture["status"] == "preprocessed"
    assert client.get(capture["frames"][0]["preview_url"]).status_code == 200
    assert len(client.get("/captures").json()) == 1
    assert client.get(f"/captures/{capture['id']}").status_code == 200
    assert client.delete(f"/captures/{capture['id']}").status_code == 204
    assert client.get(f"/captures/{capture['id']}").status_code == 404


def test_reject_invalid_files_and_mixed_video():
    bad = client.post("/captures", files=[("files", ("bad.jpg", b"not a jpg", "image/jpeg"))])
    assert bad.status_code == 415
    unsupported = client.post("/captures", files=[("files", ("data.exe", b"malware", "application/octet-stream"))])
    assert unsupported.status_code == 415
    mixed = client.post("/captures", files=[
        ("files", ("clip.mp4", b"placeholder", "video/mp4")),
        ("files", ("image.jpg", _jpeg(), "image/jpeg")),
    ])
    assert mixed.status_code == 422


def test_reject_tiny_image():
    resp = client.post("/captures", files=[("files", ("tiny.jpg", _jpeg(120, 120), "image/jpeg"))])
    assert resp.status_code == 422


def test_video_sampling_pipeline_with_mock_decoder(monkeypatch):
    """Exercise extraction without relying on CI-machine video codec availability."""
    from app import capture
    class StubVideo:
        def isOpened(self): return True
        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS: return 3.0
            if prop == cv2.CAP_PROP_FRAME_COUNT: return 9.0
            return 0
        def set(self, *_): return True
        def read(self):
            rng = np.random.default_rng(4)
            return True, rng.integers(20, 230, (480, 640, 3), dtype=np.uint8)
        def release(self): pass
    monkeypatch.setattr(capture.cv2, "VideoCapture", lambda _: StubVideo())
    response = client.post("/captures", files=[
        ("files", ("walkthrough.mp4", b"\x00\x00\x00\x18ftypisom" + b"testdata", "video/mp4"))
    ])
    assert response.status_code == 201, response.text
    data = response.json()
    assert data["source_type"] == "video"
    assert data["frame_count"] > 0
    assert all(f["timestamp_seconds"] is not None for f in data["frames"])


def test_colmap_frames_preserve_more_detail_than_gallery(tmp_path):
    response = client.post("/captures", files=[
        ("files", ("wide-room.jpg", io.BytesIO(_jpeg(2800, 900)), "image/jpeg")),
    ])
    assert response.status_code == 201, response.text
    capture = response.json()
    frame = capture["frames"][0]
    assert frame["filename"] != frame["preview_filename"]
    assert frame["preview_url"].endswith(frame["preview_filename"])
    originals = main.ASSETS_ROOT / capture["id"]
    reconstruction = cv2.imread(str(originals / frame["filename"]))
    preview = cv2.imread(str(originals / frame["preview_filename"]))
    assert max(reconstruction.shape[:2]) == 2560
    assert max(preview.shape[:2]) == 960
    assert client.get(frame["preview_url"]).status_code == 200
