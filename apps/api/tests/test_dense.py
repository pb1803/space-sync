"""Phase 5 checks: deterministic job contracts and mocked native COLMAP stages.

These tests do NOT claim a successful real GPU reconstruction or Open3D output.
That acceptance test requires room photos, a COLMAP CUDA build, and a real GPU.
"""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import dense, dense_jobs, main, reconstruction_jobs

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "test.sqlite3"))
    monkeypatch.setattr(main, "ASSETS_ROOT", tmp_path / "assets")


def fake_sparse_result(capture_id: str, sparse_id: str):
    with main.connect() as db:
        db.execute(
            "INSERT INTO captures (id, payload) VALUES (?, ?)",
            (capture_id, json.dumps({
                "id": capture_id, "status": "preprocessed",
                "frame_count": 12, "frames": [], "source_type": "photos",
            })),
        )
    job = {
        "id": sparse_id, "capture_id": capture_id, "status": "completed",
        "stage": "Complete", "progress": 100, "metrics": {},
    }
    with reconstruction_jobs.database(main.DB_PATH) as db:
        db.execute(
            "INSERT INTO reconstructions(id, capture_id, payload) VALUES (?, ?, ?)",
            (sparse_id, capture_id, json.dumps(job)),
        )
    return job


def test_preset_and_configuration_options(tmp_path):
    assert dense.PRESETS["low_vram"].image_size == 768
    assert dense.PRESETS["low_vram"].geometric_consistency is False
    assert dense.PRESETS["balanced"].geometric_consistency is True
    path = tmp_path / "patch-match.cfg"
    path.write_text("frame-001.jpg\n__auto__, 30\nframe-002.jpg\n__auto__, 6\n")
    dense.limit_patchmatch_sources(path, max_views=8)
    result = path.read_text()
    assert "__auto__, 8" in result
    assert "__auto__, 6" in result
    with pytest.raises(dense.ReconstructionError):
        dense.limit_patchmatch_sources(tmp_path / "missing", max_views=8)


def test_reuses_exact_phase4_model_and_previous_compatibility(tmp_path):
    source = tmp_path / "sfm"
    model0 = source / "sparse" / "0"
    model1 = source / "sparse" / "1"
    model0.mkdir(parents=True)
    model1.mkdir(parents=True)
    (model0 / "images.bin").write_bytes(b"a" * 10)
    (model1 / "images.bin").write_bytes(b"b" * 50)
    assert dense.sparse_input_model(source) == model1
    (source / "result.json").write_text(json.dumps({"selected_sparse_model": "0"}))
    assert dense.sparse_input_model(source) == model0
    (source / "result.json").write_text(json.dumps({"selected_sparse_model": "../private"}))
    with pytest.raises(dense.ReconstructionError):
        dense.sparse_input_model(source)


def test_colmap_command_rejects_unsupported_flags(monkeypatch):
    class Help:
        returncode = 0
        stdout = "--max_image_size"
        stderr = ""
    monkeypatch.setattr(dense.subprocess if hasattr(dense,"subprocess") else __import__("subprocess"), "run",
                        lambda *a, **k: Help())
    with pytest.raises(dense.ReconstructionError, match="does not support"):
        dense.colmap_command("colmap", "image_undistorter", [], required_options=["--not-real"])


def test_dense_pipeline_colmap_stages_and_metrics(tmp_path, monkeypatch):
    source = tmp_path / "sfm"
    image_dir = source / "images"
    image_dir.mkdir(parents=True)
    (image_dir / "frame-000.jpg").write_bytes(b"image")
    model = source / "sparse" / "0"
    model.mkdir(parents=True)
    (model / "images.bin").write_bytes(b"sparse")
    (source / "result.json").write_text(json.dumps({"selected_sparse_model": "0"}))
    dest = tmp_path / "dense"
    commands = []
    stages = []

    monkeypatch.setattr(dense, "find_colmap", lambda: "colmap")
    monkeypatch.setattr(dense, "dense_dependencies_available", lambda: True)

    def fake_colmap(exe, command, args, required_options):
        commands.append((command, args))
        if command == "image_undistorter":
            conf = dest / "workspace" / "stereo" / "patch-match.cfg"
            conf.parent.mkdir(parents=True, exist_ok=True)
            conf.write_text("frame-000.jpg\n__auto__, 30\n")
        elif command == "patch_match_stereo":
            depth = dest / "workspace" / "stereo" / "depth_maps"
            depth.mkdir(parents=True, exist_ok=True)
            (depth / "frame-000.jpg.photometric.bin").write_bytes(b"depth")
        elif command == "stereo_fusion":
            (dest / "fused.ply").write_bytes(b"ply\n" + b"data" * 50)
    monkeypatch.setattr(dense, "colmap_command", fake_colmap)

    def fake_mesh(path, target, preset, progress):
        assert path == dest / "fused.ply"
        assert preset.image_size == 768
        progress("Meshing", 90)
        (target / "clean-mesh.ply").write_bytes(b"mesh")
        (target / "reconstructed-room.glb").write_bytes(b"glb")
        return {
            "raw_fused_points": 5000, "filtered_points": 4500,
            "mesh_vertices": 2000, "mesh_triangles": 3800,
            "glb_bytes": 3, "bounds_colmap_units": [[0,0,0],[1,1,1]],
            "surface_method": "Open3D Poisson",
        }
    monkeypatch.setattr(dense, "build_mesh", fake_mesh)
    result = dense.run_dense_reconstruction(
        source, dest, "low_vram",
        lambda stage, n: stages.append((stage, n)),
    )
    assert [command for command, _ in commands] == [
        "image_undistorter", "patch_match_stereo", "stereo_fusion"
    ]
    assert result["depth_maps"] == 1
    assert result["geometry_scale"] == "uncalibrated"
    assert "arbitrary" in result["note"]
    assert stages[-1][1] == 100
    assert "__auto__, 8" in (
        dest / "workspace" / "stereo" / "patch-match.cfg"
    ).read_text()
    assert "--PatchMatchStereo.geom_consistency" in commands[1][1]
    flag = commands[1][1].index("--PatchMatchStereo.geom_consistency")
    assert commands[1][1][flag + 1] == "0"
    assert "photometric" in commands[2][1]
    assert json.loads((dest / "metrics.json").read_text())["mesh_triangles"] == 3800


def test_dense_pipeline_rejects_absent_depth_maps(tmp_path, monkeypatch):
    source = tmp_path / "sfm"
    (source / "images").mkdir(parents=True)
    (source / "images" / "image.jpg").write_bytes(b"im")
    sparse = source / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "images.bin").write_bytes(b"data")
    monkeypatch.setattr(dense, "find_colmap", lambda: "colmap")
    monkeypatch.setattr(dense, "dense_dependencies_available", lambda: True)
    def fake(exe, command, args, required_options):
        if command == "image_undistorter":
            cfg = tmp_path / "result" / "workspace" / "stereo" / "patch-match.cfg"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text("image.jpg\n__auto__, 20\n")
    monkeypatch.setattr(dense, "colmap_command", fake)
    with pytest.raises(dense.ReconstructionError, match="no depth maps"):
        dense.run_dense_reconstruction(
            source, tmp_path / "result", "low_vram", lambda *a: None
        )


def test_dense_api_dependencies_and_sparse_gate(monkeypatch):
    capture_id, sparse_id = str(uuid4()), str(uuid4())
    fake_sparse_result(capture_id, sparse_id)
    # No GPU dependencies installed in CI.
    monkeypatch.setattr(main, "find_colmap", lambda: None)
    response = client.post(f"/reconstructions/{sparse_id}/dense")
    assert response.status_code == 503
    assert client.get("/dense/capabilities").status_code == 200
    assert client.get(f"/reconstructions/{sparse_id}/dense").status_code == 404
    assert client.get(f"/dense/{uuid4()}/mesh.glb").status_code == 404


def test_complete_dense_job_api_and_capture_cleanup(monkeypatch):
    capture_id, sparse_id = str(uuid4()), str(uuid4())
    fake_sparse_result(capture_id, sparse_id)
    monkeypatch.setattr(main, "find_colmap", lambda: "colmap")
    monkeypatch.setattr(main, "dense_dependencies_available", lambda: True)

    class InstantExecutor:
        def submit(self, fn, *args):
            return fn(*args)

    monkeypatch.setattr(dense_jobs, "EXECUTOR", InstantExecutor())
    def fake_run(sparse_root, result_root, quality, progress):
        result_root.mkdir(parents=True)
        progress("Generating surfaces", 85)
        (result_root / "reconstructed-room.glb").write_bytes(b"glb")
        (result_root / "clean-mesh.ply").write_bytes(b"ply-mesh")
        (result_root / "fused.ply").write_bytes(b"ply-cloud")
        metrics = {
            "quality": quality, "image_max_size": 768,
            "depth_maps": 12, "raw_fused_points": 5000,
            "filtered_points": 4300, "mesh_vertices": 2300,
            "mesh_triangles": 4200, "glb_bytes": 3,
        }
        (result_root / "metrics.json").write_text(json.dumps(metrics))
        return metrics
    monkeypatch.setattr(dense_jobs, "run_dense_reconstruction", fake_run)
    first = client.post(f"/reconstructions/{sparse_id}/dense?quality=low_vram")
    assert first.status_code == 202, first.text
    dense_id = first.json()["id"]
    completed = client.get(f"/dense/{dense_id}").json()
    assert completed["status"] == "completed"
    assert completed["metrics"]["mesh_triangles"] == 4200
    assert client.get(f"/reconstructions/{sparse_id}/dense").json()["id"] == dense_id
    assert client.get(f"/dense/{dense_id}/metrics").json()["depth_maps"] == 12
    for suffix in ("mesh.glb", "mesh.ply", "point-cloud.ply"):
        assert client.get(f"/dense/{dense_id}/{suffix}").status_code == 200
    # Repeated request with same quality does not consume GPU for no reason.
    assert client.post(f"/reconstructions/{sparse_id}/dense").json()["id"] == dense_id
    assert client.delete(f"/captures/{capture_id}").status_code == 204
    assert client.get(f"/dense/{dense_id}").status_code == 404


def test_active_dense_job_blocks_capture_deletion(monkeypatch):
    capture_id, sparse_id = str(uuid4()), str(uuid4())
    fake_sparse_result(capture_id, sparse_id)
    monkeypatch.setattr(main, "find_colmap", lambda: "colmap")
    monkeypatch.setattr(main, "dense_dependencies_available", lambda: True)

    class WaitingExecutor:
        def submit(self, fn, *args):
            return None
    monkeypatch.setattr(dense_jobs, "EXECUTOR", WaitingExecutor())
    response = client.post(f"/reconstructions/{sparse_id}/dense")
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert client.delete(f"/captures/{capture_id}").status_code == 409
    assert client.get(f"/dense/{response.json()['id']}/mesh.glb").status_code == 409
