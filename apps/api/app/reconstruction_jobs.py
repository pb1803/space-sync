"""Persistent local SfM job metadata and a bounded in-process worker queue.

For development on one computer / one Uvicorn process. Multi-worker and hosted
deployments will need a durable external queue in a later phase.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4
import json
import sqlite3

from .sfm import ReconstructionError, run_sparse_reconstruction

EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="space-sync-colmap")
SCHEDULE_LOCK = Lock()


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def database(path: str) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=30)
    db.execute(
        "CREATE TABLE IF NOT EXISTS reconstructions "
        "(id TEXT PRIMARY KEY, capture_id TEXT NOT NULL, payload TEXT NOT NULL)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS idx_reconstruction_capture ON reconstructions (capture_id)")
    return db


def get_job(db_path: str, job_id: str) -> dict | None:
    with database(db_path) as db:
        row = db.execute("SELECT payload FROM reconstructions WHERE id = ?", (job_id,)).fetchone()
    return json.loads(row[0]) if row else None


def latest_for_capture(db_path: str, capture_id: str) -> dict | None:
    with database(db_path) as db:
        rows = db.execute(
            "SELECT payload FROM reconstructions WHERE capture_id = ? ORDER BY rowid DESC LIMIT 1",
            (capture_id,),
        ).fetchone()
    return json.loads(rows[0]) if rows else None


def any_active_for_capture(db_path: str, capture_id: str) -> bool:
    with database(db_path) as db:
        rows = db.execute("SELECT payload FROM reconstructions WHERE capture_id = ?", (capture_id,)).fetchall()
    return any(json.loads(row[0])["status"] in ("queued", "running") for row in rows)


def update_job(db_path: str, job_id: str, **fields: object) -> dict:
    with database(db_path) as db:
        row = db.execute("SELECT payload FROM reconstructions WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise ReconstructionError("Reconstruction job not found")
        data = json.loads(row[0])
        data.update(fields)
        data["updated_at"] = timestamp()
        db.execute("UPDATE reconstructions SET payload = ? WHERE id = ?", (json.dumps(data), job_id))
    return data


def process_job(
    db_path: str,
    assets_root: Path,
    capture: dict,
    job_id: str,
    use_gpu: bool,
) -> None:
    capture_id = capture["id"]
    output_dir = assets_root / capture_id / "reconstructions" / job_id
    try:
        update_job(db_path, job_id, status="running", stage="Preparing image frames", progress=5)
        output_dir.mkdir(parents=True, exist_ok=True)

        def progress(stage: str, percent: int) -> None:
            update_job(db_path, job_id, stage=stage, progress=percent)

        result = run_sparse_reconstruction(
            capture,
            assets_root / capture_id,
            output_dir,
            use_gpu,
            progress,
        )
        update_job(
            db_path, job_id, status="completed", stage="Complete",
            progress=100, metrics={
                "registered_images": result["registered_images"],
                "input_images": result["input_images"],
                "sparse_points": result["sparse_points"],
                "mean_reprojection_error_pixels": result["mean_reprojection_error_pixels"],
            },
        )
    except Exception as exc:
        # Never fabricate successful geometry after a COLMAP failure.
        update_job(
            db_path, job_id, status="failed", stage="Reconstruction failed",
            error=str(exc)[:1500],
        )


def enqueue(
    db_path: str,
    assets_root: Path,
    capture: dict,
    use_gpu: bool,
) -> dict:
    with SCHEDULE_LOCK:
        capture_id = capture["id"]
        existing = latest_for_capture(db_path, capture_id)
        if existing and any_active_for_capture(db_path, capture_id):
            return existing
        job_id = str(uuid4())
        job = {
            "id": job_id,
            "capture_id": capture_id,
            "status": "queued",
            "stage": "Waiting for reconstruction worker",
            "progress": 0,
            "use_gpu": use_gpu,
            "error": None,
            "metrics": None,
            "created_at": timestamp(),
            "updated_at": timestamp(),
        }
        with database(db_path) as db:
            db.execute(
                "INSERT INTO reconstructions(id, capture_id, payload) VALUES (?, ?, ?)",
                (job_id, capture_id, json.dumps(job)),
            )
        EXECUTOR.submit(process_job, db_path, assets_root, capture, job_id, use_gpu)
        return job
