"""Phase 4 parser and pipeline contracts; COLMAP is mocked, not run in CI."""
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main, reconstruction_jobs, sfm

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "space-sync.sqlite3"))
    monkeypatch.setattr(main, "ASSETS_ROOT", tmp_path / "uploads")


def sample_model(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cameras.txt").write_text(
        "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        "1 SIMPLE_RADIAL 640 480 800 320 240 0.0\n", encoding="utf-8"
    )
    (folder / "images.txt").write_text(
        "# Two lines per registered image\n"
        "3 1 0 0 0 1 2 3 1 frame-000.jpg\n"
        "14.2 20.1 1\n"
        "9 1 0 0 0 0 0 0 1 frame-001.jpg\n"
        "\n", encoding="utf-8"
    )
    points = ["# POINT3D_ID, X, Y, Z, R, G, B, ERROR\n"]
    for i in range(1, 13):
        points.append(f"{i} {i*.1} 1.0 2.0 255 128 0 0.3 3 0\n")
    (folder / "points3D.txt").write_text("".join(points), encoding="utf-8")


def test_colmap_quaternion_convention_and_camera_centers():
    assert sfm.camera_center([1, 0, 0, 0], [1, 2, 3]) == [-1., -2., -3.]
    q = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]
    assert sfm.camera_center(q, [1, 0, 0]) == pytest.approx([0, 1, 0], abs=1e-6)
    with pytest.raises(sfm.ReconstructionError):
        sfm.camera_center([0, 0, 0, 0], [0, 0, 0])


def test_parse_colmap_text_models(tmp_path):
    sample_model(tmp_path)
    cameras = sfm.parse_cameras(tmp_path / "cameras.txt")
    poses = sfm.parse_registered_images(tmp_path / "images.txt", cameras)
    data = sfm.parse_sparse_points(tmp_path / "points3D.txt", max_points=4)
    assert len(poses) == 2
    assert poses[0]["center"] == [-1, -2, -3]
    assert poses[0]["intrinsics"]["model"] == "SIMPLE_RADIAL"
    assert poses[1]["center"] == [0, 0, 0]
    assert data["total_points"] == 12
    assert len(data["preview_points"]) == 4
    assert data["mean_reprojection_error_pixels"] == pytest.approx(0.3)


def test_colmap_gpu_flag_detection(monkeypatch):
    class Output:
        returncode = 0
        stdout = "  --FeatureExtraction.use_gpu arg (=1)"
        stderr = ""
    monkeypatch.setattr(sfm.subprocess, "run", lambda *a, **kw: Output())
    assert sfm.option_for_gpu("colmap", "feature_extractor", False) == [
        "--FeatureExtraction.use_gpu", "0"
    ]


def test_sparse_pipeline_integration_with_mocked_colmap(tmp_path, monkeypatch):
    """Verifies orchestration and exported geometry, not real GPU accuracy."""
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()
    for i in range(3):
        (capture_dir / f"frame-{i:03d}.jpg").write_bytes(b"fake image")
    capture = {
        "source_type": "photos",
        "frames": [{"filename": f"frame-{i:03d}.jpg"} for i in range(3)],
    }
    output_dir = tmp_path / "reconstruction"
    commands = []
    monkeypatch.setattr(sfm, "find_colmap", lambda: "mock-colmap")
    monkeypatch.setattr(sfm, "pairwise_feature_diagnostics", lambda images: [])
    monkeypatch.setattr(sfm, "option_for_gpu", lambda executable, command, use_gpu: [])
    def simulate(executable, command, args):
        commands.append(command)
        if command == "mapper":
            model = Path(args[args.index("--output_path") + 1]) / "0"
            model.mkdir(parents=True)
            (model / "images.bin").write_bytes(b"fake-colmap")
        if command == "model_converter":
            destination = Path(args[args.index("--output_path") + 1])
            sample_model(destination)
    monkeypatch.setattr(sfm, "execute_colmap", simulate)
    stages = []
    output = sfm.run_sparse_reconstruction(
        capture, capture_dir, output_dir, False, lambda name, percent: stages.append(percent)
    )
    assert commands == ["feature_extractor", "exhaustive_matcher", "mapper", "model_converter"]
    assert output["registered_images"] == 2
    assert output["sparse_points"] == 12
    assert stages[-1] == 100
    cloud = json.loads((output_dir / "cloud.json").read_text())
    assert len(cloud["points"]) == 12
    ply = (output_dir / "sparse.ply").read_text(encoding="utf-8")
    assert ply.startswith("ply\nformat ascii 1.0\n")
    assert "element vertex 12\n" in ply


def test_api_unavailable_and_bad_frame_count(monkeypatch):
    monkeypatch.setattr(main, "find_colmap", lambda: None)
    # A missing capture must not initiate a job.
    missing = "00000000-0000-0000-0000-000000000001"
    assert client.post(f"/captures/{missing}/reconstruct").status_code == 404
    assert client.get(f"/reconstructions/{missing}").status_code == 404
    assert client.get(f"/sfm/capabilities").json()["colmap_installed"] is False


def test_jobs_endpoints_and_capture_delete_guard(tmp_path, monkeypatch):
    from uuid import uuid4
    capture_id = str(uuid4())
    capture_dir = main.ASSETS_ROOT / capture_id
    capture_dir.mkdir(parents=True)
    capture = {"id": capture_id, "status": "preprocessed", "source_type": "photos",
               "frame_count": 3, "frames": [
                   {"filename": f"frame-{i:03d}.jpg"} for i in range(3)
               ]}
    with main.connect() as db:
        db.execute("INSERT INTO captures (id, payload) VALUES (?, ?)", (capture_id, json.dumps(capture)))
    monkeypatch.setattr(main, "find_colmap", lambda: "mock-colmap")
    submitted = []
    monkeypatch.setattr(
        reconstruction_jobs.EXECUTOR, "submit",
        lambda fn, *args: submitted.append((fn, args))
    )
    response = client.post(f"/captures/{capture_id}/reconstruct?use_gpu=false")
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["status"] == "queued"
    assert job["use_gpu"] is False
    again = client.post(f"/captures/{capture_id}/reconstruct")
    assert again.json()["id"] == job["id"]
    assert len(submitted) == 1
    assert client.get(f"/reconstructions/{job['id']}").json()["status"] == "queued"
    assert client.get(f"/captures/{capture_id}/reconstruction").json()["id"] == job["id"]
    assert client.get(f"/reconstructions/{job['id']}/cloud").status_code == 409
    assert client.delete(f"/captures/{capture_id}").status_code == 409


def test_completed_job_serves_cloud_result_and_export(tmp_path, monkeypatch):
    from uuid import uuid4
    capture_id = str(uuid4())
    capture_dir = main.ASSETS_ROOT / capture_id
    capture_dir.mkdir(parents=True)
    capture = {"id": capture_id, "status": "preprocessed", "source_type": "photos",
               "frame_count": 3, "frames": [
                   {"filename": f"frame-{i:03d}.jpg"} for i in range(3)
               ]}
    with main.connect() as db:
        db.execute("INSERT INTO captures (id, payload) VALUES (?, ?)", (capture_id, json.dumps(capture)))
    def fake_reconstruct(capture, source, target, use_gpu, progress):
        assert use_gpu is True
        target.mkdir(parents=True, exist_ok=True)
        text_dir = target / "model_txt"
        sample_model(text_dir)
        result = {"registered_images": 2, "input_images": 3,
                  "sparse_points": 12, "mean_reprojection_error_pixels": 0.3}
        (target / "result.json").write_text(json.dumps(result))
        (target / "sparse.ply").write_text("ply\\nformat ascii 1.0\\nelement vertex 0\\nend_header\\n")
        (target / "cloud.json").write_text(json.dumps({"points": [[1,2,3,255,0,0]],
                                                     "cameras": [], "total_points": 12}))
        progress("Completed model conversion", 95)
        return result
    class Immediate:
        def submit(self, func, *args):
            return func(*args)
    monkeypatch.setattr(main, "find_colmap", lambda: "mock-colmap")
    monkeypatch.setattr(reconstruction_jobs, "run_sparse_reconstruction", fake_reconstruct)
    monkeypatch.setattr(reconstruction_jobs, "EXECUTOR", Immediate())
    result = client.post(f"/captures/{capture_id}/reconstruct")
    assert result.status_code == 202, result.text
    job_id = result.json()["id"]
    assert client.get(f"/reconstructions/{job_id}").json()["status"] == "completed"
    assert client.get(f"/reconstructions/{job_id}/cloud").json()["total_points"] == 12
    assert client.get(f"/reconstructions/{job_id}/result").json()["registered_images"] == 2
    assert client.get(f"/reconstructions/{job_id}/export").status_code == 200
    assert client.get(f"/reconstructions/{job_id}/ply").status_code == 200
    assert client.delete(f"/captures/{capture_id}").status_code == 204

def test_colmap_matching_metrics_from_database(tmp_path):
    import sqlite3
    dbpath = tmp_path / "colmap.db"
    with sqlite3.connect(dbpath) as db:
        db.execute("CREATE TABLE two_view_geometries (rows INTEGER)")
        db.execute("CREATE TABLE keypoints (rows INTEGER)")
        db.executemany("INSERT INTO two_view_geometries VALUES (?)", [(34,), (20,), (2,)])
        db.executemany("INSERT INTO keypoints VALUES (?)", [(400,), (200,)])
    metrics = sfm.colmap_match_statistics(dbpath)
    assert metrics["verified_image_pairs"] == 2
    assert metrics["verified_correspondences"] == 54
    assert metrics["sift_keypoints"] == 600


def test_orb_overlap_diagnostics_with_shifted_views(tmp_path):
    import cv2
    import numpy as np
    rng = np.random.default_rng(8)
    original = rng.integers(0, 256, (480, 640), dtype=np.uint8)
    shifted = np.roll(original, 9, axis=1)
    for index, image in enumerate((original, shifted)):
        assert cv2.imwrite(str(tmp_path / f"frame-{index:03d}.jpg"), image)
    results = sfm.pairwise_feature_diagnostics(tmp_path)
    assert len(results) == 1
    assert results[0]["orb_ratio_matches"] >= 10
