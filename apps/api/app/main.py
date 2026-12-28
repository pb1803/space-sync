"""Space Sync local development API. Uploads remain on the owner's machine."""
from __future__ import annotations

from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal
from uuid import UUID, uuid4
import json
import os
import shutil
import zipfile
import sqlite3
import cv2

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, model_validator

from .reconstruction_jobs import any_active_for_capture, database as job_database, enqueue, get_job, latest_for_capture
from .sfm import find_colmap
from .dense import PRESETS, dense_dependencies_available
from .dense_jobs import (
    any_active_for_capture as any_dense_active_for_capture,
    database as dense_database,
    enqueue_dense, get_dense_job, latest_for_sparse,
)
from .room_analysis_jobs import (
    any_active_for_capture as any_analysis_active_for_capture,
    analysis_path, database as analysis_database, enqueue_analysis, latest_analysis,
)
from .room_understanding import RoomUnderstandingError, propose_editable_room, draft_room_from_dimensions
from .single_view import inference_available, MODEL_ID, NOTE as SINGLE_VIEW_NOTE
from .overlap import cached_overlap
from .job_recovery import recover_interrupted_jobs
from .room_validation import validate_room
from .neural_geometry import MODEL_IDS, MAX_INTERACTIVE_VIEWS, model_available
from .neural_jobs import (
    database as neural_database, get_job as get_neural_job, latest_job as latest_neural,
    active_for_capture as active_neural, enqueue as enqueue_neural,
    job_dir as neural_job_dir, enqueue_analysis as enqueue_neural_analysis,
)
from .single_view_jobs import (
    active_for_capture as active_single_view, connect as single_view_connect,
    get_job as get_single_view_job, latest as latest_single_view, queue as queue_single_view,
)


from .capture import (
    CaptureError, IMAGE_TYPES, VIDEO_TYPES, MAX_FILES, MAX_IMAGE_BYTES,
    MAX_TOTAL_BYTES, MAX_VIDEO_BYTES, is_signature_valid, process_image, process_video,
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Single-local-worker development mode: prior-process GPU jobs cannot resume.
    recover_interrupted_jobs(DB_PATH)
    yield


app = FastAPI(title="Space Sync API", version="0.7.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)
DB_PATH = os.environ.get("SPACE_SYNC_DB", "space_sync.sqlite3")
ASSETS_ROOT = Path(os.environ.get("SPACE_SYNC_ASSETS", "uploads"))


class Furniture(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["sofa", "table", "bed", "chair", "cabinet"]
    position: tuple[float, float, float]
    rotation: float = 0


class ScanProvenance(BaseModel):
    dense_id: UUID
    floor_plane_id: int = Field(ge=0, le=30)
    meters_per_unit: float = Field(gt=0, allow_inf_nan=False)
    measured_distance_m: float | None = Field(default=None, gt=0, le=30, allow_inf_nan=False)
    scale_basis: Literal["measured","approximate_user_dimensions"] = "measured"
    origin_xyz_colmap: tuple[float, float, float]
    width_axis_xyz: tuple[float, float, float]
    up_axis_xyz: tuple[float, float, float]
    length_axis_xyz: tuple[float, float, float]
    model_kind: Literal["dense", "neural"] = "dense"


class RoomCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    width: float = Field(ge=1, le=20)
    length: float = Field(ge=1, le=20)
    height: float = Field(ge=1, le=20)
    items: list[Furniture] = Field(default_factory=list, max_length=300)
    source: ScanProvenance | None = None

    @model_validator(mode="after")
    def validate_placements(self):
        validate_room(self.width,self.length,self.height,self.items)
        return self


class Room(RoomCreate):
    id: UUID


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH, timeout=20)
    db.execute("CREATE TABLE IF NOT EXISTS rooms (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS captures (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    return db


def _fetch(table: Literal["rooms", "captures"], identifier: UUID) -> str:
    with connect() as db:
        record = db.execute(f"SELECT payload FROM {table} WHERE id = ?", (str(identifier),)).fetchone()
    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")
    return str(record[0])


@app.get("/health")
def health():
    return {"status": "ok", "version": "0.7.0"}


@app.post("/rooms", response_model=Room, status_code=201)
def create_room(data: RoomCreate):
    room = Room(id=uuid4(), **data.model_dump())
    with connect() as db:
        db.execute("INSERT INTO rooms (id, payload) VALUES (?, ?)", (str(room.id), room.model_dump_json()))
    return room


@app.get("/rooms", response_model=list[Room])
def list_rooms():
    with connect() as db:
        rows = db.execute("SELECT payload FROM rooms ORDER BY rowid DESC").fetchall()
    return [Room.model_validate_json(row[0]) for row in rows]


@app.get("/rooms/{room_id}", response_model=Room)
def get_room(room_id: UUID):
    return Room.model_validate_json(_fetch("rooms", room_id))


@app.put("/rooms/{room_id}", response_model=Room)
def update_room(room_id: UUID, data: RoomCreate):
    room = Room(id=room_id, **data.model_dump())
    with connect() as db:
        updated = db.execute("UPDATE rooms SET payload = ? WHERE id = ?", (room.model_dump_json(), str(room_id)))
        if updated.rowcount == 0:
            raise HTTPException(status_code=404, detail="Room not found")
    return room


@app.delete("/rooms/{room_id}", status_code=204)
def delete_room(room_id: UUID):
    with connect() as db:
        removed = db.execute("DELETE FROM rooms WHERE id = ?", (str(room_id),))
        if removed.rowcount == 0:
            raise HTTPException(status_code=404, detail="Room not found")


@app.post("/captures", status_code=201)
async def upload_capture(files: list[UploadFile] = File(...)):
    if not (1 <= len(files) <= MAX_FILES):
        raise HTTPException(status_code=422, detail="Provide between 1 and 30 files")
    suffixes = [Path(f.filename or "").suffix.lower() for f in files]
    if any(s not in IMAGE_TYPES | VIDEO_TYPES for s in suffixes):
        raise HTTPException(status_code=415, detail="Supported files: JPG, PNG, WebP, MP4, MOV, WebM")
    if any(s in VIDEO_TYPES for s in suffixes) and len(files) != 1:
        raise HTTPException(status_code=422, detail="Upload one video or a collection of photos, not both")
    capture_id = uuid4()
    capture_dir = ASSETS_ROOT / str(capture_id)
    capture_dir.mkdir(parents=True, exist_ok=False)
    total = 0
    frames = []
    source_names = []
    try:
        for index, uploaded in enumerate(files):
            suffix = suffixes[index]
            max_bytes = MAX_IMAGE_BYTES if suffix in IMAGE_TYPES else MAX_VIDEO_BYTES
            target = capture_dir / f"original-{index:03d}{suffix}"
            size = 0
            with target.open("wb") as stream:
                while chunk := await uploaded.read(1024 * 1024):
                    size += len(chunk)
                    total += len(chunk)
                    if size > max_bytes or total > MAX_TOTAL_BYTES:
                        raise HTTPException(status_code=413, detail="Upload exceeds file or total size limits")
                    stream.write(chunk)
            if size == 0 or not is_signature_valid(target, suffix):
                raise HTTPException(status_code=415, detail=f"File {index + 1} has an invalid signature")
            source_names.append(Path((uploaded.filename or "upload").replace("\\", "/")).name[:150])
            if suffix in IMAGE_TYPES:
                frames.append(await run_in_threadpool(process_image, target, capture_dir, f"frame-{index:03d}"))
            else:
                frames.extend(await run_in_threadpool(process_video, target, capture_dir))
        capture = {
            "id": str(capture_id),
            "status": "preprocessed",
            "source_type": "video" if suffixes[0] in VIDEO_TYPES else "photos",
            "source_files": source_names,
            "frame_count": len(frames),
            "frames": [
                {**frame, "preview_url": f"/captures/{capture_id}/frames/{frame.get('preview_filename', frame['filename'])}"}
                for frame in frames
            ],
            "note": "Frames inspected and extracted; camera poses and 3D geometry not yet generated.",
        }
        with connect() as db:
            db.execute("INSERT INTO captures (id, payload) VALUES (?, ?)", (str(capture_id), json.dumps(capture)))
        return capture
    except (CaptureError, OSError, cv2.error) as exc:
        shutil.rmtree(capture_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        shutil.rmtree(capture_dir, ignore_errors=True)
        raise
    finally:
        for uploaded in files:
            await uploaded.close()


@app.get("/captures")
def list_captures():
    with connect() as db:
        rows = db.execute("SELECT payload FROM captures ORDER BY rowid DESC").fetchall()
    return [json.loads(row[0]) for row in rows]


@app.get("/captures/{capture_id}")
def get_capture(capture_id: UUID):
    return json.loads(_fetch("captures", capture_id))


@app.get("/captures/{capture_id}/frames/{filename}")
def get_frame(capture_id: UUID, filename: str):
    capture = json.loads(_fetch("captures", capture_id))
    if filename not in {f.get("preview_filename", f["filename"]) for f in capture["frames"]}:
        raise HTTPException(status_code=404, detail="Frame not found")
    target = ASSETS_ROOT / str(capture_id) / filename
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Frame file missing")
    return FileResponse(target, media_type="image/jpeg")


@app.delete("/captures/{capture_id}", status_code=204)
def delete_capture(capture_id: UUID):
    _fetch("captures", capture_id)
    if (
        any_active_for_capture(DB_PATH, str(capture_id))
        or any_dense_active_for_capture(DB_PATH, str(capture_id))
        or any_analysis_active_for_capture(DB_PATH, str(capture_id))
        or active_single_view(DB_PATH, str(capture_id))
        or active_neural(DB_PATH, str(capture_id))
    ):
        raise HTTPException(status_code=409, detail="Cannot delete a capture while reconstruction is running")
    with connect() as db:
        db.execute("DELETE FROM captures WHERE id = ?", (str(capture_id),))
    with job_database(DB_PATH) as db:
        db.execute("DELETE FROM reconstructions WHERE capture_id = ?", (str(capture_id),))
    with dense_database(DB_PATH) as db:
        db.execute("DELETE FROM dense_jobs WHERE capture_id = ?", (str(capture_id),))
    with analysis_database(DB_PATH) as db:
        db.execute("DELETE FROM room_analyses WHERE capture_id = ?", (str(capture_id),))
    with single_view_connect(DB_PATH) as db:
        db.execute("DELETE FROM single_view_jobs WHERE capture_id = ?", (str(capture_id),))
    with neural_database(DB_PATH) as db:
        db.execute("DELETE FROM neural_jobs WHERE capture_id=?", (str(capture_id),))
    shutil.rmtree(ASSETS_ROOT / str(capture_id), ignore_errors=True)


@app.get("/sfm/capabilities")
def reconstruction_capabilities():
    executable = find_colmap()
    return {
        "colmap_installed": executable is not None,
        "colmap_executable": executable,
        "supports_cpu_fallback": True,
        "phase": "Sparse Structure from Motion — not dense mesh reconstruction",
    }


@app.post("/captures/{capture_id}/reconstruct", status_code=202)
def reconstruct_capture(capture_id: UUID, use_gpu: bool = True):
    capture = json.loads(_fetch("captures", capture_id))
    if capture["frame_count"] < 3:
        raise HTTPException(status_code=422, detail="At least 3 captured frames are required; 8–25 recommended")
    if find_colmap() is None:
        raise HTTPException(
            status_code=503,
            detail="COLMAP unavailable. Install the local COLMAP CLI and set SPACE_SYNC_COLMAP_BIN or add it to PATH.",
        )
    return enqueue(DB_PATH, ASSETS_ROOT, capture, use_gpu)


@app.get("/captures/{capture_id}/reconstruction")
def capture_reconstruction(capture_id: UUID):
    _fetch("captures", capture_id)
    job = latest_for_capture(DB_PATH, str(capture_id))
    if job is None:
        raise HTTPException(status_code=404, detail="No reconstruction has been started")
    return job


def _valid_job(job_id: UUID) -> dict:
    job = get_job(DB_PATH, str(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Reconstruction not found")
    return job


def _result_dir(job: dict) -> Path:
    return ASSETS_ROOT / job["capture_id"] / "reconstructions" / job["id"]


@app.get("/reconstructions/{job_id}")
def reconstruction_status(job_id: UUID):
    return _valid_job(job_id)


@app.get("/reconstructions/{job_id}/result")
def reconstruction_result(job_id: UUID):
    job = _valid_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Reconstruction has not completed")
    result_path = _result_dir(job) / "result.json"
    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="Result file is missing")
    return json.loads(result_path.read_text(encoding="utf-8"))


@app.get("/reconstructions/{job_id}/cloud")
def reconstruction_cloud(job_id: UUID):
    job = _valid_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Reconstruction has not completed")
    cloud_path = _result_dir(job) / "cloud.json"
    if not cloud_path.is_file():
        raise HTTPException(status_code=404, detail="Sparse cloud is missing")
    return FileResponse(cloud_path, media_type="application/json")


@app.get("/reconstructions/{job_id}/ply")
def export_sparse_ply(job_id: UUID):
    job = _valid_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Reconstruction has not completed")
    ply_path = _result_dir(job) / "sparse.ply"
    if not ply_path.is_file():
        raise HTTPException(status_code=404, detail="Sparse PLY file is missing")
    return FileResponse(ply_path, media_type="application/octet-stream", filename="space-sync-sparse.ply")


@app.get("/reconstructions/{job_id}/export")
def export_sparse_model(job_id: UUID):
    job = _valid_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Reconstruction has not completed")
    result_dir = _result_dir(job)
    txt_dir = result_dir / "model_txt"
    required_files = ["cameras.txt", "images.txt", "points3D.txt"]
    if not all((txt_dir / filename).is_file() for filename in required_files):
        raise HTTPException(status_code=404, detail="COLMAP text model is missing")
    files = required_files + [filename for filename in ("rigs.txt", "frames.txt") if (txt_dir / filename).is_file()]
    archive_path = result_dir / "sparse-colmap.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in files:
            archive.write(txt_dir / filename, arcname=filename)
    return FileResponse(archive_path, media_type="application/zip", filename="space-sync-sparse-colmap.zip")


@app.get("/dense/capabilities")
def dense_capabilities():
    return {
        "colmap_installed": find_colmap() is not None,
        "mesh_dependencies_installed": dense_dependencies_available(),
        "cuda_required": True,
        "recommended_preset_for_rtx3050": "low_vram",
        "presets": {
            name: {
                "max_image_size": settings.image_size,
                "geometric_consistency": settings.geometric_consistency,
                "poisson_depth": settings.poisson_depth,
            }
            for name, settings in PRESETS.items()
        },
        "note": "GPU support must be present in the actual COLMAP build; this endpoint cannot test CUDA.",
    }


@app.post("/reconstructions/{job_id}/dense", status_code=202)
def start_dense_reconstruction(
    job_id: UUID,
    quality: Literal["low_vram", "balanced", "detailed"] = "low_vram",
):
    sparse_job = _valid_job(job_id)
    if sparse_job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Complete sparse SfM reconstruction first")
    if find_colmap() is None:
        raise HTTPException(status_code=503, detail="COLMAP executable is not installed")
    if not dense_dependencies_available():
        raise HTTPException(
            status_code=503,
            detail="Install optional Open3D + trimesh: pip install -r requirements-dense.txt",
        )
    return enqueue_dense(DB_PATH, ASSETS_ROOT, sparse_job, quality)


@app.get("/reconstructions/{job_id}/dense")
def latest_dense_reconstruction(job_id: UUID):
    _valid_job(job_id)
    record = latest_for_sparse(DB_PATH, str(job_id))
    if record is None:
        raise HTTPException(status_code=404, detail="Dense reconstruction has not started")
    return record


def _dense_job(job_id: UUID) -> dict:
    job = get_dense_job(DB_PATH, str(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Dense job not found")
    return job


def _dense_result_dir(job: dict) -> Path:
    return (
        ASSETS_ROOT / job["capture_id"] / "reconstructions" /
        job["sparse_id"] / "dense" / job["id"]
    )


@app.get("/dense/{job_id}")
def dense_job_status(job_id: UUID):
    return _dense_job(job_id)


@app.get("/dense/{job_id}/metrics")
def dense_job_metrics(job_id: UUID):
    job = _dense_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Dense reconstruction is not complete")
    path = _dense_result_dir(job) / "metrics.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Dense reconstruction metrics are missing")
    return json.loads(path.read_text(encoding="utf-8"))


def _dense_file(job_id: UUID, filename: str, media_type: str) -> FileResponse:
    job = _dense_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Dense reconstruction is not complete")
    path = _dense_result_dir(job) / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Dense reconstruction asset not found")
    return FileResponse(
        path, media_type=media_type, filename=filename if filename != "reconstructed-room.glb" else None
    )


@app.get("/dense/{job_id}/mesh.glb")
def dense_mesh_glb(job_id: UUID):
    # Inline GLB response for Three.js GLTFLoader, not an attachment.
    return _dense_file(job_id, "reconstructed-room.glb", "model/gltf-binary")


@app.get("/dense/{job_id}/mesh.ply")
def dense_mesh_ply(job_id: UUID):
    return _dense_file(job_id, "clean-mesh.ply", "application/octet-stream")


@app.get("/dense/{job_id}/point-cloud.ply")
def dense_point_cloud_ply(job_id: UUID):
    return _dense_file(job_id, "fused.ply", "application/octet-stream")


class LayoutCalibrationRequest(BaseModel):
    floor_plane_id: int = Field(ge=0, le=30)
    point_a: tuple[float, float, float]
    point_b: tuple[float, float, float]
    known_distance_m: float = Field(ge=0.1, le=30, allow_inf_nan=False)
    flip_up: bool = False


@app.post("/dense/{job_id}/analyze", status_code=202)
def start_room_plane_analysis(job_id: UUID, force: bool = False):
    job = _dense_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Dense reconstruction must complete first")
    source = _dense_result_dir(job) / "fused.ply"
    if not source.is_file():
        raise HTTPException(status_code=404, detail="Dense fused point cloud is missing")
    if not dense_dependencies_available():
        raise HTTPException(status_code=503, detail="Install optional Open3D dependencies")
    return enqueue_analysis(DB_PATH, ASSETS_ROOT, job, force=force)


@app.get("/dense/{job_id}/analysis")
def room_plane_analysis_status(job_id: UUID):
    _dense_job(job_id)
    record = latest_analysis(DB_PATH, str(job_id))
    if record is None:
        raise HTTPException(status_code=404, detail="Room analysis has not started")
    return record


def _read_plane_analysis(job_id: UUID) -> dict:
    job = _dense_job(job_id)
    record = latest_analysis(DB_PATH, str(job_id))
    if not record or record["status"] != "completed":
        raise HTTPException(status_code=409, detail="Room plane analysis is not completed")
    path = analysis_path(ASSETS_ROOT, job)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Room plane-analysis file missing")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/dense/{job_id}/planes")
def detected_room_planes(job_id: UUID):
    data = _read_plane_analysis(job_id)
    # Do not return 4,000 sampled XYZ observations to the browser.
    return {
        "status": "ready_for_floor_selection",
        "planes": data["planes"],
        "source": data["source"],
        "total_source_points": data["total_source_points"],
        "ransac_distance_threshold_colmap": data["ransac_distance_threshold_colmap"],
        "note": data["note"],
    }


@app.post("/dense/{job_id}/layout-proposal")
def room_layout_proposal(job_id: UUID, payload: LayoutCalibrationRequest):
    data = _read_plane_analysis(job_id)
    try:
        result = propose_editable_room(
            data,
            payload.floor_plane_id,
            list(payload.point_a),
            list(payload.point_b),
            payload.known_distance_m,
            payload.flip_up,
        )
        result["proposal"]["source"] = {
            "dense_id": str(job_id),
            "floor_plane_id": payload.floor_plane_id,
            "meters_per_unit": result["calibration"]["meters_per_colmap_unit"],
            "measured_distance_m": payload.known_distance_m,
            "origin_xyz_colmap": result["room_basis"]["origin_xyz_colmap"],
            "width_axis_xyz": result["room_basis"]["width_axis"],
            "up_axis_xyz": result["room_basis"]["up"],
            "length_axis_xyz": result["room_basis"]["length_axis"],
        }
        return result
    except (RoomUnderstandingError, ValueError, FloatingPointError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/captures/{capture_id}/overlap-report")
async def capture_overlap_report(capture_id: UUID):
    capture = json.loads(_fetch("captures", capture_id))
    try:
        return await run_in_threadpool(cached_overlap, capture, ASSETS_ROOT)
    except (CaptureError, OSError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/single-view/capabilities")
def single_view_capabilities():
    return {
        "available": inference_available(),
        "model": MODEL_ID,
        "mode": "single_photo_relief",
        "first_run_download": True,
        "note": SINGLE_VIEW_NOTE,
    }


@app.post("/captures/{capture_id}/single-view", status_code=202)
def start_single_view(capture_id: UUID, frame_index: int = 0):
    capture = json.loads(_fetch("captures", capture_id))
    if frame_index < 0 or frame_index >= capture["frame_count"]:
        raise HTTPException(status_code=422, detail="Select a valid uploaded photograph/frame")
    if not inference_available():
        raise HTTPException(
            status_code=503,
            detail="Install optional local AI packages: pip install -r requirements-inference.txt",
        )
    return queue_single_view(DB_PATH, ASSETS_ROOT, capture, frame_index)


@app.get("/captures/{capture_id}/single-view")
def capture_single_view(capture_id: UUID, frame_index: int = 0):
    _fetch("captures", capture_id)
    result = latest_single_view(DB_PATH, str(capture_id), frame_index)
    if result is None:
        raise HTTPException(status_code=404, detail="No single-photo model for this frame")
    return result


@app.get("/single-view/{job_id}")
def single_view_status(job_id: UUID):
    result = get_single_view_job(DB_PATH, str(job_id))
    if result is None:
        raise HTTPException(status_code=404, detail="Single-photo job not found")
    return result


def _single_view_asset(job_id: UUID, filename: str, media_type: str):
    result = get_single_view_job(DB_PATH, str(job_id))
    if result is None:
        raise HTTPException(status_code=404, detail="Single-photo job not found")
    if result["status"] != "completed":
        raise HTTPException(status_code=409, detail="Single-photo model is not ready")
    path = ASSETS_ROOT / result["capture_id"] / "single-view" / str(job_id) / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Model asset is missing")
    return FileResponse(path, media_type=media_type)


@app.get("/single-view/{job_id}/mesh.glb")
def single_view_mesh(job_id: UUID):
    return _single_view_asset(job_id, "view-relief.glb", "model/gltf-binary")


@app.get("/single-view/{job_id}/depth-preview.jpg")
def single_view_depth_preview(job_id: UUID):
    return _single_view_asset(job_id, "depth-preview.jpg", "image/jpeg")


@app.get("/neural/capabilities")
def neural_capabilities():
    return {
        "available": model_available(),
        "models": MODEL_IDS,
        "recommended": "small",
        "max_interactive_views": MAX_INTERACTIVE_VIEWS,
        "recommended_input": "10–12 connected photos",
        "processing": "overlapping four-photo DA3 batches with robust 3D alignment",
        "supported_resolutions": [336, 392, 448],
        "device_policy": "CUDA when installed; otherwise CPU",
        "limitations": "Unmeasured 3D estimates; a measured reference and floor selection are required for an editable room.",
    }


@app.post("/captures/{capture_id}/neural", status_code=202)
def start_neural_reconstruction(
    capture_id: UUID, model: Literal["small", "base"] = "small",
    resolution: int = 392,
    indices: str = "",
):
    capture = json.loads(_fetch("captures", capture_id))
    if resolution not in (336, 392, 448):
        raise HTTPException(status_code=422, detail="Resolution must be 336, 392 or 448")
    try:
        selected = [int(x.strip()) for x in indices.split(",")] if indices.strip() else list(range(capture["frame_count"]))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Provide comma-separated frame indices, for example 0,1,2,3") from exc
    if not (1 <= len(selected) <= MAX_INTERACTIVE_VIEWS) or len(set(selected)) != len(selected):
        raise HTTPException(status_code=422, detail=f"Select 1–{MAX_INTERACTIVE_VIEWS} distinct frames")
    if any(i < 0 or i >= capture["frame_count"] for i in selected):
        raise HTTPException(status_code=422, detail="One or more selected frame indices are not part of the capture")
    if not model_available():
        raise HTTPException(
            status_code=503,
            detail="DA3 not installed. See docs/hybrid-neural-pipeline.md for official local installation.",
        )
    return enqueue_neural(DB_PATH, ASSETS_ROOT, capture, model, resolution, selected)


@app.get("/captures/{capture_id}/neural")
def latest_neural_reconstruction(capture_id: UUID):
    _fetch("captures", capture_id)
    record = latest_neural(DB_PATH, str(capture_id))
    if record is None:
        raise HTTPException(status_code=404, detail="No DA3 reconstruction has started")
    return record


def _neural_job(job_id: UUID) -> dict:
    record = get_neural_job(DB_PATH, str(job_id))
    if record is None:
        raise HTTPException(status_code=404, detail="Neural reconstruction not found")
    return record


@app.get("/neural/{job_id}")
def neural_reconstruction_status(job_id: UUID):
    return _neural_job(job_id)


def _neural_file(job_id: UUID, filename: str, media_type: str):
    record = _neural_job(job_id)
    if record["status"] != "completed":
        raise HTTPException(status_code=409, detail="Neural reconstruction is not complete")
    path = neural_job_dir(ASSETS_ROOT, record) / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Neural model output is missing")
    return FileResponse(path, media_type=media_type)


@app.get("/neural/{job_id}/mesh.glb")
def neural_observed_surfaces(job_id: UUID):
    return _neural_file(job_id, "observed-surfaces.glb", "model/gltf-binary")


@app.get("/neural/{job_id}/point-cloud.ply")
def neural_point_cloud(job_id: UUID):
    return _neural_file(job_id, "predicted-cloud.ply", "application/octet-stream")


@app.get("/neural/{job_id}/metrics")
def neural_metrics(job_id: UUID):
    record = _neural_job(job_id)
    if record["status"] != "completed":
        raise HTTPException(status_code=409, detail="Neural reconstruction is incomplete")
    return record["metrics"]


@app.post("/neural/{job_id}/analyze", status_code=202)
def analyze_neural_room(job_id: UUID):
    job = _neural_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Finish neural reconstruction before plane analysis")
    if not dense_dependencies_available():
        raise HTTPException(status_code=503, detail="Install Open3D for geometric room analysis")
    return enqueue_neural_analysis(DB_PATH, ASSETS_ROOT, str(job_id))


@app.get("/neural/{job_id}/analysis")
def neural_analysis_status(job_id: UUID):
    record = _neural_job(job_id)
    state = record.get("analysis_status", "not_started")
    if state == "not_started":
        raise HTTPException(status_code=404, detail="No plane analysis has started")
    return {
        "id": str(job_id), "status": state,
        "stage": record.get("analysis_stage", ""),
        "progress": record.get("analysis_progress", 0),
        "error": record.get("analysis_error"),
        "plane_count": record.get("plane_count"),
    }


def _read_neural_analysis(job_id: UUID) -> dict:
    record = _neural_job(job_id)
    if record.get("analysis_status") != "completed":
        raise HTTPException(status_code=409, detail="Plane analysis is incomplete")
    path = neural_job_dir(ASSETS_ROOT, record) / "room-analysis.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Neural room-analysis file not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/neural/{job_id}/planes")
def neural_candidate_planes(job_id: UUID):
    result = _read_neural_analysis(job_id)
    return {"planes": result["planes"], "source": result["source"],
            "total_source_points": result["total_source_points"],
            "note": result["note"], "status":"ready_for_floor_selection"}


class QuickRoomDimensions(BaseModel):
    width: float = Field(ge=1,le=20,allow_inf_nan=False)
    length: float = Field(ge=1,le=20,allow_inf_nan=False)
    height: float = Field(ge=1,le=20,allow_inf_nan=False)
    floor_plane_id: int | None = Field(default=None,ge=0,le=30)


@app.post("/neural/{job_id}/quick-room")
def quick_neural_room(job_id: UUID, dimensions: QuickRoomDimensions):
    analysis = _read_neural_analysis(job_id)
    try:
        draft = draft_room_from_dimensions(
            analysis, dimensions.width, dimensions.length, dimensions.height,
            dimensions.floor_plane_id,
        )
    except (RoomUnderstandingError, ValueError) as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc
    basis = draft["room_basis"]
    draft["proposal"]["source"] = {
        "dense_id":str(job_id),
        "model_kind":"neural",
        "scale_basis":"approximate_user_dimensions",
        "floor_plane_id":draft["floor_plane_id"],
        "meters_per_unit":draft["scale"],
        "measured_distance_m":None,
        "origin_xyz_colmap":basis["origin_xyz_colmap"],
        "width_axis_xyz":basis["width_axis"],
        "up_axis_xyz":basis["up"],
        "length_axis_xyz":basis["length_axis"],
    }
    return draft


@app.post("/neural/{job_id}/layout-proposal")
def neural_layout_proposal(job_id: UUID, payload: LayoutCalibrationRequest):
    analysis = _read_neural_analysis(job_id)
    try:
        proposed = propose_editable_room(
            analysis, payload.floor_plane_id,
            list(payload.point_a), list(payload.point_b),
            payload.known_distance_m, payload.flip_up,
        )
    except (RoomUnderstandingError, ValueError, FloatingPointError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    proposed["proposal"]["source"] = {
        "dense_id": str(job_id),
        "model_kind": "neural",
        "floor_plane_id": payload.floor_plane_id,
        "meters_per_unit": proposed["calibration"]["meters_per_colmap_unit"],
        "measured_distance_m": payload.known_distance_m,
        "origin_xyz_colmap": proposed["room_basis"]["origin_xyz_colmap"],
        "width_axis_xyz": proposed["room_basis"]["width_axis"],
        "up_axis_xyz": proposed["room_basis"]["up"],
        "length_axis_xyz": proposed["room_basis"]["length_axis"],
    }
    proposed["warnings"].append(
        "Neural geometry is estimated, not measured. Check every wall position and room dimension before use."
    )
    return proposed
