"""Phase 6 native point-cloud smoke test, opt-in on laptop with Open3D installed.

Run from apps/api:
  $env:SPACE_SYNC_RUN_NATIVE_TESTS="1"
  python -m pytest tests/test_room_understanding_native.py -q
"""
import os
import numpy as np
import pytest

from app.room_understanding import analyze_dense_cloud

pytestmark=pytest.mark.skipif(
    os.getenv("SPACE_SYNC_RUN_NATIVE_TESTS")!="1",
    reason="Open3D native geometry smoke test is opt-in",
)


def test_open3d_segment_room_planes(tmp_path):
    o3d=pytest.importorskip("open3d")
    rng=np.random.default_rng(77)
    n=2600
    floor=np.column_stack([
        rng.uniform(-2,2,n),
        rng.normal(0,.002,n),
        rng.uniform(-3,3,n),
    ])
    wall=np.column_stack([
        rng.normal(-2,.002,n),
        rng.uniform(0,3,n),
        rng.uniform(-3,3,n),
    ])
    ceiling=np.column_stack([
        rng.uniform(-2,2,n//2),
        rng.normal(3,.002,n//2),
        rng.uniform(-3,3,n//2),
    ])
    points=np.vstack([floor,wall,ceiling])
    cloud=o3d.geometry.PointCloud()
    cloud.points=o3d.utility.Vector3dVector(points)
    input_file=tmp_path/"room.ply"
    assert o3d.io.write_point_cloud(str(input_file),cloud)
    target=tmp_path/"analysis.json"
    result=analyze_dense_cloud(input_file,target)
    assert target.is_file()
    assert result["source"]=="actual_colmap_dense_point_cloud"
    assert len(result["planes"])>=2
    assert all(p["semantic"]=="unclassified" for p in result["planes"])
    assert all(len(p["corners"])==4 for p in result["planes"])
