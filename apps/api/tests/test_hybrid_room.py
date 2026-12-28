"""Regression tests for the conservative global-camera reconstruction path."""
from pathlib import Path

import pytest

from scripts.evaluate_hybrid_room import camera_quality, select_photos


def test_camera_quality_passes_supported_global_model():
    result = {"input_images": 12, "registered_images": 11,
              "sparse_points": 1800, "mean_reprojection_error_pixels": 1.2}
    report = camera_quality(result)
    assert report["status"] == "pass"
    assert report["registration_fraction"] == pytest.approx(11 / 12, abs=1e-4)


def test_camera_quality_rejects_partial_pose_registration():
    result = {"input_images": 12, "registered_images": 7,
              "sparse_points": 1587, "mean_reprojection_error_pixels": .69}
    report = camera_quality(result)
    assert report["status"] == "insufficient_camera_geometry"
    assert report["registered_cameras"] == 7


def test_camera_quality_rejects_bad_reprojection_even_with_all_views():
    result = {"input_images": 12, "registered_images": 12,
              "sparse_points": 2800, "mean_reprojection_error_pixels": 11.7}
    assert camera_quality(result)["status"] == "insufficient_camera_geometry"


def test_camera_quality_rejects_absent_error_and_too_few_points():
    result = {"input_images": 12, "registered_images": 12,
              "sparse_points": 44, "mean_reprojection_error_pixels": None}
    assert len(camera_quality(result)["issues"]) == 2


def test_select_photos_excludes_originals_and_previews(tmp_path: Path):
    for name in ("frame-000.jpg", "frame-001.jpg", "frame-002.png",
                 "original-000.jpg", "frame-003-preview.jpg"):
        (tmp_path / name).write_bytes(b"fake")
    photos = select_photos(tmp_path)
    assert [p.name for p in photos] == [
        "frame-000.jpg", "frame-001.jpg", "frame-002.png"
    ]


def test_select_photos_rejects_empty_directory(tmp_path: Path):
    with pytest.raises(ValueError, match="3"):
        select_photos(tmp_path)


def test_review_shell_exports_five_surfaces(tmp_path: Path):
    trimesh = pytest.importorskip("trimesh")
    from scripts.evaluate_hybrid_room import export_room_shell
    target = tmp_path / "room.glb"
    export_room_shell({"width": 4, "length": 5, "height": 2.8}, target)
    scene = trimesh.load(str(target), force="scene")
    assert target.stat().st_size > 1000
    assert len(scene.geometry) == 5


def test_review_shell_rejects_invalid_dimensions(tmp_path: Path):
    from scripts.evaluate_hybrid_room import export_room_shell
    with pytest.raises(ValueError):
        export_room_shell({"width": 0, "length": 5, "height": 3}, tmp_path / "bad.glb")
