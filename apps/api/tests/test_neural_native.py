"""Optional native neural geometry smoke test: executes real GLB+binary PLY export.

No real DA3 checkpoint is downloaded; use benchmark_da3.py for trained-model
validation on the local RTX 3050. From apps/api:
  $env:SPACE_SYNC_RUN_NATIVE_TESTS = "1"
  .\\.venv\\Scripts\\python.exe -m pytest tests/test_neural_native.py -q
"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import neural_geometry

pytestmark=pytest.mark.skipif(
    os.getenv("SPACE_SYNC_RUN_NATIVE_TESTS") != "1",
    reason="Native trimesh/torch GLB/Ply test is opt-in",
)


def test_neural_projection_scene_GLTF_and_ply(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    trimesh=pytest.importorskip("trimesh")
    h,w=60,80
    depth=np.empty((2,h,w),dtype=np.float32)
    depth[0]=2.0
    depth[1]=2.2
    colors=np.full((2,h,w,3),160,dtype=np.uint8)
    K=np.array([[90,0,w/2],[0,90,h/2],[0,0,1]],dtype=np.float32)
    E=np.column_stack([np.eye(3),np.zeros(3)]).astype(np.float32)
    E2=E.copy();E2[0,3]=-.25

    class FakeModel:
        def inference(self,**kwargs):
            assert len(kwargs["image"])==2
            return SimpleNamespace(
                depth=depth, processed_images=colors,
                intrinsics=np.stack([K,K]),
                extrinsics=np.stack([E,E2]),
                conf=np.ones_like(depth),
            )
    monkeypatch.setattr(neural_geometry,"_load_model",
                        lambda name:(FakeModel(),"cpu"))
    photos=[tmp_path/"room1.jpg",tmp_path/"room2.jpg"]
    for p in photos:p.write_bytes(b"mock-frame")
    folder=tmp_path/"neural"
    result=neural_geometry.generate_neural_scene(
        photos,folder,"small",336,lambda *args:None,
    )
    assert result["input_views"]==2
    assert result["visible_triangles"]>1000
    assert result["observed_vertices"]>1000
    assert (folder/"predicted-cloud.ply").stat().st_size>500
    assert (folder/"fused.ply").is_file()
    model=trimesh.load(folder/"observed-surfaces.glb",force="scene")
    assert len(model.geometry)==2
    assert sum(len(mesh.faces) for mesh in model.geometry.values())>1000
