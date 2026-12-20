"""Optional CPU-side Open3D/GLB smoke test, opt-in for the user's laptop.

Run with SPACE_SYNC_RUN_NATIVE_TESTS=1 pytest tests/test_dense_native.py -q
This verifies native Open3D and GLB export with synthetic geometry.
Real-room COLMAP CUDA reconstruction still needs a separate acceptance test.
"""
import os

import numpy as np
import pytest

from app.dense import DensePreset, build_mesh

pytestmark = pytest.mark.skipif(
    os.getenv("SPACE_SYNC_RUN_NATIVE_TESTS") != "1",
    reason="Native Open3D test is opt-in; requires local requirements-dense.txt",
)


def test_open3d_poisson_mesh_and_glb_export(tmp_path):
    o3d = pytest.importorskip("open3d")
    pytest.importorskip("trimesh")
    rng = np.random.default_rng(11)
    phi = rng.uniform(0, 2 * np.pi, 2200)
    cos_theta = rng.uniform(-1, 1, 2200)
    sin_theta = np.sqrt(1 - cos_theta * cos_theta)
    points = np.column_stack([
        sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta
    ])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.normals = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(
        np.tile(np.array([[0.65, 0.72, 0.85]]), (len(points), 1))
    )
    fused = tmp_path / "synthetic-sphere.ply"
    assert o3d.io.write_point_cloud(str(fused), cloud)

    mesh_dir = tmp_path / "out"
    stats = build_mesh(
        fused, mesh_dir,
        DensePreset(768, 6, 5000, 20000, 8, False),
        lambda stage, percent: None,
    )
    assert stats["mesh_vertices"] > 100
    assert stats["mesh_triangles"] > 100
    assert (mesh_dir / "clean-mesh.ply").is_file()
    assert (mesh_dir / "reconstructed-room.glb").stat().st_size > 500
