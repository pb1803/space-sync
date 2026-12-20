"""Phase 6 local analysis jobs; no asynchronous work is claimed after this chat.

These are ordinary local API jobs, processed by the running FastAPI worker.
"""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4
import json
import sqlite3

from .reconstruction_jobs import EXECUTOR, SCHEDULE_LOCK, timestamp
from .room_understanding import analyze_dense_cloud


def database(db_path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path, timeout=30)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS room_analyses ("
        "id TEXT PRIMARY KEY, capture_id TEXT NOT NULL, dense_id TEXT NOT NULL, payload TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS room_analyses_capture ON room_analyses(capture_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS room_analyses_dense ON room_analyses(dense_id)"
    )
    return connection


def latest_analysis(db_path: str, dense_id: str) -> dict | None:
    with database(db_path) as db:
        row = db.execute(
            "SELECT payload FROM room_analyses WHERE dense_id=? ORDER BY rowid DESC LIMIT 1",
            (dense_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None


def any_active_for_capture(db_path: str, capture_id: str) -> bool:
    with database(db_path) as db:
        rows = db.execute(
            "SELECT payload FROM room_analyses WHERE capture_id=?", (capture_id,)
        ).fetchall()
    return any(json.loads(row[0])["status"] in ("queued", "running") for row in rows)


def update_analysis(db_path: str, analysis_id: str, **updates: object) -> dict:
    with database(db_path) as db:
        row = db.execute(
            "SELECT payload FROM room_analyses WHERE id=?", (analysis_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Room analysis job not found")
        data = json.loads(row[0])
        data.update(updates)
        data["updated_at"] = timestamp()
        db.execute(
            "UPDATE room_analyses SET payload=? WHERE id=?",
            (json.dumps(data), analysis_id),
        )
        return data


def analysis_path(assets_root: Path, dense_job: dict) -> Path:
    return (
        assets_root / dense_job["capture_id"] / "reconstructions" /
        dense_job["sparse_id"] / "dense" / dense_job["id"] /
        "room-analysis.json"
    )


def process_analysis(
    db_path: str, assets_root: Path, dense_job: dict, analysis_id: str,
) -> None:
    path = analysis_path(assets_root, dense_job)
    try:
        update_analysis(
            db_path, analysis_id, status="running", progress=8,
            stage="Reading reconstructed room point cloud",
        )

        def progress(stage: str, percent: int) -> None:
            update_analysis(db_path, analysis_id, stage=stage, progress=percent)

        result = analyze_dense_cloud(
            path.parent / "fused.ply", path, progress,
        )
        update_analysis(
            db_path, analysis_id, status="completed", stage="Candidates ready for review",
            progress=100, plane_count=len(result["planes"]),
        )
    except Exception as exc:
        update_analysis(
            db_path, analysis_id, status="failed", stage="Plane analysis failed",
            error=str(exc)[:1600],
        )


def enqueue_analysis(
    db_path: str, assets_root: Path, dense_job: dict, force: bool = False,
) -> dict:
    if dense_job["status"] != "completed":
        raise ValueError("Dense model must complete before plane analysis")
    with SCHEDULE_LOCK:
        existing = latest_analysis(db_path, dense_job["id"])
        if existing and existing["status"] in ("queued", "running"):
            return existing
        if existing and existing["status"] == "completed" and not force:
            return existing
        analysis_id = str(uuid4())
        job = {
            "id": analysis_id,
            "capture_id": dense_job["capture_id"],
            "dense_id": dense_job["id"],
            "status": "queued", "stage": "Waiting for geometry worker",
            "progress": 0, "plane_count": None, "error": None,
            "created_at": timestamp(), "updated_at": timestamp(),
        }
        with database(db_path) as db:
            db.execute(
                "INSERT INTO room_analyses(id,capture_id,dense_id,payload) VALUES (?,?,?,?)",
                (analysis_id, dense_job["capture_id"], dense_job["id"], json.dumps(job)),
            )
        EXECUTOR.submit(process_analysis, db_path, assets_root, dense_job, analysis_id)
        return job
