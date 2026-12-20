"""Phase 6 numerical and API tests; native RANSAC is separately opt-in."""
from __future__ import annotations

import json
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import dense_jobs, main, room_analysis_jobs, room_understanding

client=TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path/"test.sqlite3"))
    monkeypatch.setattr(main, "ASSETS_ROOT", tmp_path/"uploads")


def synthetic_room():
    # Arbitrarily oriented camera coordinates are allowed: this test uses
    # a convenient Y-up system solely to obtain known measurements.
    floor_points=np.array([
        [x, 0.0, z]
        for x in np.linspace(-2,2,25)
        for z in np.linspace(-3,3,25)
    ])
    wall_points=np.array([
        [-2.0,y,z]
        for y in np.linspace(0,3,17)
        for z in np.linspace(-3,3,27)
    ])
    ceiling_points=np.array([
        [x,3.0,z]
        for x in np.linspace(-2,2,15)
        for z in np.linspace(-3,3,15)
    ])
    floor=room_understanding.plane_descriptor(
        [0,1,0,0],floor_points,0,1200
    )
    wall=room_understanding.plane_descriptor(
        [1,0,0,2],wall_points,1,1200
    )
    ceiling=room_understanding.plane_descriptor(
        [0,1,0,-3],ceiling_points,2,1200
    )
    all_points=np.vstack([floor_points,wall_points,ceiling_points])
    rng=np.random.default_rng(17)
    sample=all_points[rng.choice(len(all_points),350,replace=False)]
    return {
        "planes":[floor,wall,ceiling],
        "scene_bounds":{"min":[-2,0,-3],"max":[2,3,3]},
        "scene_sample":sample.tolist(),
        "status":"completed","source":"actual_colmap_dense_point_cloud",
        "total_source_points":1200,"ransac_distance_threshold_colmap":.01,
        "note":"Choose floor.",
    }


def test_plane_descriptor_and_robust_geometry():
    floor=synthetic_room()["planes"][0]
    assert floor["area_units2"]>15
    assert floor["support_points"]==625
    assert len(floor["corners"])==4
    assert np.allclose(floor["normal"],[0,1,0])
    with pytest.raises(room_understanding.RoomUnderstandingError):
        room_understanding.plane_descriptor([0,0,0,0],np.ones((30,3)),0,100)


def test_propose_room_using_measured_reference():
    analysis=synthetic_room()
    result=room_understanding.propose_editable_room(
        analysis,0,[-2,0,-3],[2,0,-3],4.0
    )
    layout=result["proposal"]
    assert result["status"]=="awaiting_user_confirmation"
    assert layout["items"]==[]
    assert abs(layout["width"]-4)<.6
    assert abs(layout["length"]-6)<.7
    assert abs(layout["height"]-3)<.5
    assert result["calibration"]["meters_per_colmap_unit"]==1
    axes=result["room_basis"]
    assert np.allclose(
        np.cross(axes["width_axis"],axes["up"]),
        axes["length_axis"],atol=1e-5,
    )
    assert abs(np.dot(axes["width_axis"],axes["up"]))<1e-5
    labels={p["id"]:p["label"] for p in result["surface_labels"]}
    assert labels[0]=="floor"
    assert labels[1]=="wall_candidate"
    assert labels[2]=="ceiling_candidate"
    assert any("estimated" in warning.lower() for warning in result["warnings"])


def test_refuses_unmeasured_or_invalid_room():
    data=synthetic_room()
    with pytest.raises(room_understanding.RoomUnderstandingError,match="too close"):
        room_understanding.propose_editable_room(data,0,[0,0,0],[0,0,0],1)
    with pytest.raises(room_understanding.RoomUnderstandingError,match="Select a plane"):
        room_understanding.propose_editable_room(data,99,[0,0,0],[2,0,0],2)
    with pytest.raises(room_understanding.RoomUnderstandingError,match="outside"):
        room_understanding.propose_editable_room(data,0,[1000,0,0],[2,0,0],2)
    with pytest.raises(room_understanding.RoomUnderstandingError,match="outside editor limits"):
        room_understanding.propose_editable_room(data,0,[0,0,0],[2,0,0],20)


def fake_completed_dense_job():
    capture_id=str(uuid4())
    sparse_id=str(uuid4())
    dense_id=str(uuid4())
    data={
        "id":dense_id,"sparse_id":sparse_id,"capture_id":capture_id,
        "status":"completed","quality":"low_vram",
    }
    with main.connect() as db:
        db.execute(
            "INSERT INTO captures(id,payload) VALUES (?,?)",
            (capture_id,json.dumps({
                "id":capture_id,"frame_count":10,"frames":[],"status":"preprocessed"
            })),
        )
    with dense_jobs.database(main.DB_PATH) as db:
        db.execute(
            "INSERT INTO dense_jobs(id,capture_id,sparse_id,payload) VALUES (?,?,?,?)",
            (dense_id,capture_id,sparse_id,json.dumps(data)),
        )
    cloud=room_analysis_jobs.analysis_path(main.ASSETS_ROOT,data).parent
    cloud.mkdir(parents=True,exist_ok=True)
    (cloud/"fused.ply").write_bytes(b"mock-cloud")
    return data


def test_phase6_analysis_to_review_api(monkeypatch):
    dense=fake_completed_dense_job()
    dense_id=dense["id"]
    assert client.get(f"/dense/{dense_id}/analysis").status_code==404
    assert client.get(f"/dense/{dense_id}/planes").status_code==409
    monkeypatch.setattr(main,"dense_dependencies_available",lambda:True)

    class Instant:
        def submit(self,fn,*args):
            fn(*args)
    monkeypatch.setattr(room_analysis_jobs,"EXECUTOR",Instant())
    def fake_analysis(input_file,output_file,progress):
        assert input_file.is_file()
        progress("Detecting candidates",50)
        data=synthetic_room()
        output_file.write_text(json.dumps(data))
        return data
    monkeypatch.setattr(room_analysis_jobs,"analyze_dense_cloud",fake_analysis)
    response=client.post(f"/dense/{dense_id}/analyze")
    assert response.status_code==202,response.text
    status=client.get(f"/dense/{dense_id}/analysis").json()
    assert status["status"]=="completed"
    assert status["plane_count"]==3
    planes=client.get(f"/dense/{dense_id}/planes")
    assert planes.status_code==200
    assert len(planes.json()["planes"])==3
    assert "scene_sample" not in planes.json()
    assert client.post(f"/dense/{dense_id}/analyze").json()["id"]==response.json()["id"]
    body={
        "floor_plane_id":0,"point_a":[-2,0,-3],
        "point_b":[2,0,-3],"known_distance_m":4.0,
        "flip_up":False,
    }
    proposed=client.post(f"/dense/{dense_id}/layout-proposal",json=body)
    assert proposed.status_code==200,proposed.text
    assert proposed.json()["proposal"]["width"]>3
    assert proposed.json()["status"]=="awaiting_user_confirmation"
    scanned_room=proposed.json()["proposal"]
    assert scanned_room["source"]["dense_id"]==dense_id
    assert scanned_room["source"]["meters_per_unit"]==1
    assert len(scanned_room["source"]["origin_xyz_colmap"])==3
    saved=client.post("/rooms",json=scanned_room)
    assert saved.status_code==201,saved.text
    assert client.get(f"/rooms/{saved.json()['id']}").json()["source"]["dense_id"]==dense_id
    body["known_distance_m"]=0
    assert client.post(f"/dense/{dense_id}/layout-proposal",json=body).status_code==422
    assert client.delete(f"/captures/{dense['capture_id']}").status_code==204
    assert client.get(f"/dense/{dense_id}/analysis").status_code==404


def test_active_analysis_blocks_capture_delete(monkeypatch):
    dense=fake_completed_dense_job()
    monkeypatch.setattr(main,"dense_dependencies_available",lambda:True)

    class Pending:
        def submit(self,fn,*args): return None
    monkeypatch.setattr(room_analysis_jobs,"EXECUTOR",Pending())
    response=client.post(f"/dense/{dense['id']}/analyze")
    assert response.status_code==202
    assert response.json()["status"]=="queued"
    assert client.delete(f"/captures/{dense['capture_id']}").status_code==409


def test_unfinished_dense_cannot_analyze(monkeypatch):
    dense=fake_completed_dense_job()
    with dense_jobs.database(main.DB_PATH) as db:
        dense["status"]="running"
        db.execute(
            "UPDATE dense_jobs SET payload=? WHERE id=?",
            (json.dumps(dense),dense["id"]),
        )
    assert client.post(f"/dense/{dense['id']}/analyze").status_code==409
