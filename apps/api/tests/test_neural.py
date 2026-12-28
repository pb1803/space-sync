"""Neural Space Sync contracts: camera-frame projection, no invented room, API jobs.

Heavy DA3 checkpoint download and CUDA memory testing are deliberately not run
in CI. The benchmark must be executed with the user's real frames on the GPU.
"""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main, neural_geometry, neural_jobs

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "space-sync.sqlite3"))
    monkeypatch.setattr(main, "ASSETS_ROOT", tmp_path / "uploads")


def test_w2c_projection_respects_camera_translation():
    h,w=40,60
    depths=np.full((h,w),2,dtype=np.float32)
    depths[:,w//2:]+=np.linspace(0,0.2,w-w//2,dtype=np.float32)
    colors=np.zeros((h,w,3),dtype=np.uint8)
    colors[:,:,0]=155
    K=np.array([[70,0,w/2],[0,70,h/2],[0,0,1]],dtype=float)
    E=np.column_stack([np.eye(3),np.zeros(3)])
    xyz,faces,rgba=neural_geometry.project_depth_view(depths,colors,K,E, resolution=45)
    assert xyz.shape[1]==3 and rgba.shape[1]==4
    assert faces.shape[1]==3 and len(faces)>100
    assert np.isfinite(xyz).all()
    assert 1.9<np.median(xyz[:,2])<2.3
    E2=E.copy()
    E2[0,3]=1.
    xyz2,_,_=neural_geometry.project_depth_view(depths,colors,K,E2,resolution=45)
    assert np.median(xyz2[:,0]-xyz[:,0])==pytest.approx(-1,abs=1e-5)


def test_rejects_invalid_camera_and_depth():
    depth=np.ones((20,30),dtype=np.float32)
    image=np.zeros((20,30,3),dtype=np.uint8)
    K=np.eye(3)
    E=np.column_stack([np.eye(3),np.zeros(3)])
    with pytest.raises(neural_geometry.NeuralError):
        neural_geometry.project_depth_view(depth,np.zeros((10,10,3),dtype=np.uint8),K,E)
    with pytest.raises(neural_geometry.NeuralError):
        neural_geometry.project_depth_view(depth,image,np.zeros((3,3)),E)
    with pytest.raises(neural_geometry.NeuralError):
        neural_geometry.project_depth_view(np.ones((4,3)),image,K,E)


def make_capture(frames=6):
    identifier=str(uuid4())
    source=main.ASSETS_ROOT/identifier
    source.mkdir(parents=True)
    files=[]
    for i in range(frames):
        name=f"frame-{i:03d}.jpg"
        (source/name).write_bytes(b"fake-but-present")
        files.append({"filename":name,"width":640,"height":480})
    record={"id":identifier,"source_type":"photos","frame_count":frames,
            "frames":files,"status":"preprocessed"}
    with main.connect() as db:
        db.execute("INSERT INTO captures(id,payload) VALUES (?,?)",
                   (identifier,json.dumps(record)))
    return record


def test_neural_dependency_check_and_selection_validation(monkeypatch):
    cap=make_capture()
    monkeypatch.setattr(main,"model_available",lambda:False)
    assert client.post(f"/captures/{cap['id']}/neural").status_code==503
    assert client.post(f"/captures/{cap['id']}/neural?indices=10").status_code==422
    assert client.post(f"/captures/{cap['id']}/neural?indices=0,0").status_code==422
    assert client.post(f"/captures/{cap['id']}/neural?indices=x").status_code==422
    assert client.get("/neural/capabilities").status_code==200


def test_local_neural_job_progress_assets_and_delete(monkeypatch):
    cap=make_capture()
    monkeypatch.setattr(main,"model_available",lambda:True)

    class Immediate:
        def submit(self,fn,*args):return fn(*args)

    monkeypatch.setattr(neural_jobs,"EXECUTOR",Immediate())
    def fake_infer(images,out,model,resolution,progress):
        assert len(images)==3 and model=="small" and resolution==336
        out.mkdir(parents=True,exist_ok=True)
        progress("Estimating depth",38)
        (out/"observed-surfaces.glb").write_bytes(b"fake-glb")
        (out/"predicted-cloud.ply").write_bytes(b"ply")
        return {"mode":"neural_multi_view","observed_vertices":1000,
                "visible_triangles":500,"scene_scale":"arbitrary"}
    monkeypatch.setattr(neural_jobs,"generate_neural_scene",fake_infer)
    response=client.post(f"/captures/{cap['id']}/neural?model=small&resolution=336&indices=0,2,4")
    assert response.status_code==202,response.text
    job=response.json()
    assert client.get(f"/neural/{job['id']}").json()["status"]=="completed"
    assert client.get(f"/neural/{job['id']}/mesh.glb").status_code==200
    assert client.get(f"/neural/{job['id']}/point-cloud.ply").status_code==200
    assert client.get(f"/neural/{job['id']}/metrics").json()["scene_scale"]=="arbitrary"
    assert client.post(f"/captures/{cap['id']}/neural?model=small&resolution=336&indices=0,2,4").json()["id"]==job["id"]
    assert client.get(f"/captures/{cap['id']}/neural").json()["id"]==job["id"]
    assert client.get(f"/neural/{job['id']}/planes").status_code==409
    assert client.delete(f"/captures/{cap['id']}").status_code==204
    assert client.get(f"/neural/{job['id']}").status_code==404


def test_neural_analysis_calibrated_room_provenance(monkeypatch):
    cap=make_capture()
    monkeypatch.setattr(main,"model_available",lambda:True)
    monkeypatch.setattr(main,"dense_dependencies_available",lambda:True)
    class NoWork:
        def submit(self,fn,*args):return None
    monkeypatch.setattr(neural_jobs,"EXECUTOR",NoWork())
    response=client.post(f"/captures/{cap['id']}/neural?indices=0,1")
    job=response.json()
    assert client.delete(f"/captures/{cap['id']}").status_code==409
    neural_jobs.update(main.DB_PATH,job["id"],status="completed")
    output=neural_jobs.job_dir(main.ASSETS_ROOT,job)
    output.mkdir(parents=True,exist_ok=True)
    (output/"fused.ply").write_bytes(b"mock")
    q=client.post(f"/neural/{job['id']}/analyze")
    assert q.status_code==202,q.text
    assert client.get(f"/neural/{job['id']}/analysis").json()["status"]=="queued"
    assert client.delete(f"/captures/{cap['id']}").status_code==409
    neural_jobs.update(main.DB_PATH,job["id"],analysis_status="completed")
    from app.room_understanding import plane_descriptor
    floor=np.array([[x,0,z] for x in np.linspace(-2,2,25)
                    for z in np.linspace(-3,3,25)])
    wall=np.array([[-2,y,z] for y in np.linspace(0,3,17)
                   for z in np.linspace(-3,3,27)])
    ceiling=np.array([[x,3,z] for x in np.linspace(-2,2,15)
                      for z in np.linspace(-3,3,15)])
    sample=np.vstack([floor,wall,ceiling])
    analysis={
        "planes":[plane_descriptor([0,1,0,0],floor,0,1200),
                  plane_descriptor([1,0,0,2],wall,1,1200),
                  plane_descriptor([0,1,0,-3],ceiling,2,1200)],
        "scene_bounds":{"min":[-2,0,-3],"max":[2,3,3]},
        "scene_sample":sample.tolist(),"status":"completed",
    }
    (output/"room-analysis.json").write_text(json.dumps(analysis))
    quick=client.post(f"/neural/{job['id']}/quick-room",json={
        "width":4.0,"length":5.0,"height":2.8,
    })
    assert quick.status_code==200,quick.text
    drafted=quick.json()["proposal"]
    assert drafted["name"]=="Room from photos"
    assert drafted["source"]["scale_basis"]=="approximate_user_dimensions"
    assert drafted["source"]["measured_distance_m"] is None
    assert drafted["source"]["model_kind"]=="neural"
    assert client.post("/rooms",json=drafted).status_code==201
    assert client.post(f"/neural/{job['id']}/quick-room",json={
        "width":0.3,"length":5,"height":2.8,
    }).status_code==422

    proposed=client.post(f"/neural/{job['id']}/layout-proposal",json={
        "floor_plane_id":0,"point_a":[-2,0,-3],"point_b":[2,0,-3],
        "known_distance_m":4,"flip_up":False,
    })
    assert proposed.status_code==200,proposed.text
    room=proposed.json()["proposal"]
    assert room["source"]["model_kind"]=="neural"
    assert room["items"]==[]
    saved=client.post("/rooms",json=room)
    assert saved.status_code==201,saved.text
    assert client.get(f"/rooms/{saved.json()['id']}").json()["source"]["model_kind"]=="neural"


def test_twelve_photo_upload_uses_every_view_without_manual_selection(monkeypatch):
    cap=make_capture(12)
    monkeypatch.setattr(main,"model_available",lambda:True)

    class Deferred:
        def submit(self,fn,*args):return None

    monkeypatch.setattr(neural_jobs,"EXECUTOR",Deferred())
    response=client.post(f"/captures/{cap['id']}/neural")
    assert response.status_code==202,response.text
    job=response.json()
    assert job["model"]=="small"
    assert len(job["indices"])==12
    assert job["indices"]==list(range(12))
    assert job["status"]=="queued"
