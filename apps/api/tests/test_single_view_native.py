"""Optional native GLB smoke test for single-photo relief on a local laptop.

Only tests texture export with a synthetic depth map; no trained checkpoint is
loaded and no internet access is used.

PowerShell, from apps/api:
  $env:SPACE_SYNC_RUN_NATIVE_TESTS = "1"
  .\.venv\Scripts\python.exe -m pytest tests/test_single_view_native.py -q
"""
from pathlib import Path
import os
import numpy as np
import pytest

from app import single_view

pytestmark = pytest.mark.skipif(
    os.getenv("SPACE_SYNC_RUN_NATIVE_TESTS") != "1",
    reason="Optional native trimesh/Pillow GLB smoke test",
)


def test_export_textured_single_view_glb(tmp_path, monkeypatch):
    PIL = pytest.importorskip("PIL")
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image

    source = tmp_path / "photo.jpg"
    Image.new("RGB", (800, 600), (190, 140, 100)).save(source)
    rows, cols = 200, 250
    grad = np.tile(np.linspace(.1, .9, cols, dtype=np.float32), (rows, 1))
    monkeypatch.setattr(single_view, "infer_relative_depth",
                        lambda image: (grad, "cpu", "test-depth-stub"))
    steps = []
    result = single_view.run_single_photo(
        source, tmp_path / "output", lambda stage, pct: steps.append(pct),
    )
    assert steps[-1] == 100
    assert result["scale"] == "not_metric"
    model_path = tmp_path / "output" / "view-relief.glb"
    assert model_path.stat().st_size > 500
    mesh = trimesh.load(str(model_path), force="mesh")
    assert len(mesh.vertices) > 1000
    assert len(mesh.faces) > 1000
    assert (tmp_path / "output" / "depth-preview.jpg").exists()
