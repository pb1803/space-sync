"""Reconstruction-mode tests (no large pretrained model download in CI)."""
import json
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main, single_view, single_view_jobs

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "space-sync.sqlite3"))
    monkeypatch.setattr(main, "ASSETS_ROOT", tmp_path / "uploads")


def create_capture(frame_count: int = 1):
    capture_id = str(uuid4())
    folder = main.ASSETS_ROOT / capture_id
    folder.mkdir(parents=True)
    frames = []
    for i in range(frame_count):
        filename = f"frame-{i:03d}.jpg"
        (folder / filename).write_bytes(b"placeholder")
        frames.append({"filename": filename, "width": 640, "height": 480})
    capture = {
        "id": capture_id, "source_type": "photos",
        "frame_count": frame_count, "frames": frames, "status": "preprocessed",
    }
    with main.connect() as db:
        db.execute(
            "INSERT INTO captures(id,payload) VALUES(?,?)",
            (capture_id, json.dumps(capture)),
        )
    return capture


def test_relief_mesh_geometry_from_smooth_depth():
    x = np.linspace(0, 1, 200, dtype=np.float32)
    data = np.tile(x[None, :], (150, 1))
    vertices, faces, uv, heatmap = single_view.depth_to_relief(data, columns=100)
    assert vertices.shape == (7500, 3)
    assert faces.shape[1] == 3
    assert len(faces) > 10000
    assert uv.shape == (7500, 2)
    assert np.isfinite(vertices).all()
    assert np.all((uv >= 0) & (uv <= 1))
    assert len(np.unique(vertices[:,2])) > 20
    assert heatmap.shape == (75, 100)


def test_relief_depth_validation():
    with pytest.raises(single_view.SingleViewError):
        single_view.depth_to_relief(np.ones((40, 40), dtype=np.float32))
    with pytest.raises(single_view.SingleViewError):
        single_view.depth_to_relief(np.zeros((5, 5), dtype=np.float32))
    source = np.full((40, 40), np.nan, dtype=np.float32)
    with pytest.raises(single_view.SingleViewError):
        single_view.depth_to_relief(source)


def test_single_photo_requires_optional_local_ai(monkeypatch):
    capture = create_capture()
    monkeypatch.setattr(main, "inference_available", lambda: False)
    assert client.post(f"/captures/{capture['id']}/single-view").status_code == 503
    assert client.post(f"/captures/{capture['id']}/single-view?frame_index=3").status_code == 422
    assert client.get(f"/captures/{capture['id']}/single-view").status_code == 404


def test_single_view_jobs_and_local_3d_assets(monkeypatch):
    capture = create_capture(2)
    monkeypatch.setattr(main, "inference_available", lambda: True)

    class Immediate:
        def submit(self, fn, *args):
            fn(*args)

    monkeypatch.setattr(single_view_jobs, "EXECUTOR", Immediate())
    def fake_predict(source, output_dir, progress):
        assert source.name in ("frame-000.jpg", "frame-001.jpg")
        output_dir.mkdir(parents=True, exist_ok=True)
        progress("Local model inference", 55)
        (output_dir / "view-relief.glb").write_bytes(b"fake GLB")
        (output_dir / "depth-preview.jpg").write_bytes(b"fake JPEG")
        return {
            "mode": "single_photo_relief", "depth_type": "relative",
            "scale": "not_metric", "vertices": 500, "triangles": 400,
            "note": single_view.NOTE,
        }
    monkeypatch.setattr(single_view_jobs, "run_single_photo", fake_predict)
    response = client.post(f"/captures/{capture['id']}/single-view?frame_index=0")
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    job = client.get(f"/single-view/{job_id}").json()
    assert job["status"] == "completed"
    assert job["metrics"]["scale"] == "not_metric"
    assert client.post(f"/captures/{capture['id']}/single-view?frame_index=0").json()["id"] == job_id
    assert client.get(f"/single-view/{job_id}/mesh.glb").status_code == 200
    assert client.get(f"/single-view/{job_id}/depth-preview.jpg").status_code == 200
    second = client.post(f"/captures/{capture['id']}/single-view?frame_index=1")
    assert second.status_code == 202
    assert second.json()["id"] != job_id
    assert client.delete(f"/captures/{capture['id']}").status_code == 204
    assert client.get(f"/single-view/{job_id}").status_code == 404


def test_active_single_photo_job_prevents_capture_deletion(monkeypatch):
    capture = create_capture()
    monkeypatch.setattr(main, "inference_available", lambda: True)

    class Deferred:
        def submit(self, fn, *args):
            return None
    monkeypatch.setattr(single_view_jobs, "EXECUTOR", Deferred())
    response = client.post(f"/captures/{capture['id']}/single-view")
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert client.delete(f"/captures/{capture['id']}").status_code == 409
    assert client.get(f"/single-view/{response.json()['id']}/mesh.glb").status_code == 409
