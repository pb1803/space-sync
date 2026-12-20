"""Phase 5 local background job state and GPU resource serialization."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4
import json
import sqlite3

from .dense import PRESETS, run_dense_reconstruction
from .reconstruction_jobs import EXECUTOR, SCHEDULE_LOCK, timestamp


def database(db_path: str) -> sqlite3.Connection:
    db = sqlite3.connect(db_path, timeout=30)
    db.execute(
        "CREATE TABLE IF NOT EXISTS dense_jobs ("
        "id TEXT PRIMARY KEY, capture_id TEXT NOT NULL, sparse_id TEXT NOT NULL, "
        "payload TEXT NOT NULL)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS dense_jobs_capture ON dense_jobs (capture_id)")
    db.execute("CREATE INDEX IF NOT EXISTS dense_jobs_sparse ON dense_jobs (sparse_id)")
    return db


def get_dense_job(db_path: str, job_id: str) -> dict | None:
    with database(db_path) as db:
        row = db.execute("SELECT payload FROM dense_jobs WHERE id=?", (job_id,)).fetchone()
    return json.loads(row[0]) if row else None


def latest_for_sparse(db_path: str, sparse_id: str) -> dict | None:
    with database(db_path) as db:
        row = db.execute(
            "SELECT payload FROM dense_jobs WHERE sparse_id=? ORDER BY rowid DESC LIMIT 1",
            (sparse_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None


def any_active_for_capture(db_path: str, capture_id: str) -> bool:
    with database(db_path) as db:
        records = db.execute(
            "SELECT payload FROM dense_jobs WHERE capture_id=?", (capture_id,)
        ).fetchall()
    return any(json.loads(row[0])["status"] in ("queued", "running") for row in records)


def update_dense_job(db_path: str, job_id: str, **fields: object) -> dict:
    with database(db_path) as db:
        row = db.execute("SELECT payload FROM dense_jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise RuntimeError("Dense reconstruction job not found")
        payload = json.loads(row[0])
        payload.update(fields)
        payload["updated_at"] = timestamp()
        db.execute(
            "UPDATE dense_jobs SET payload=? WHERE id=?",
            (json.dumps(payload), job_id),
        )
        return payload


def process_dense_job(
    db_path: str, assets_root: Path,
    sparse_job: dict, dense_id: str, quality: str,
) -> None:
    capture_id = sparse_job["capture_id"]
    sparse_id = sparse_job["id"]
    sparse_dir = assets_root / capture_id / "reconstructions" / sparse_id
    dense_dir = sparse_dir / "dense" / dense_id
    try:
        update_dense_job(
            db_path, dense_id, status="running",
            stage="Preparing dense stereo workspace", progress=4,
        )

        def progress(stage: str, percent: int) -> None:
            update_dense_job(db_path, dense_id, stage=stage, progress=percent)

        metrics = run_dense_reconstruction(
            sparse_dir, dense_dir, quality, progress,
        )
        update_dense_job(
            db_path, dense_id, status="completed", stage="Ready to inspect",
            progress=100, metrics=metrics,
        )
    except Exception as exc:
        update_dense_job(
            db_path, dense_id, status="failed", stage="Dense reconstruction failed",
            error=str(exc)[:1800],
        )


def enqueue_dense(
    db_path: str, assets_root: Path,
    sparse_job: dict, quality: str,
) -> dict:
    if quality not in PRESETS:
        raise ValueError("Invalid dense reconstruction quality")
    if sparse_job["status"] != "completed":
        raise ValueError("Sparse reconstruction must finish before dense meshing")
    with SCHEDULE_LOCK:
        existing = latest_for_sparse(db_path, sparse_job["id"])
        if existing and existing["status"] in ("queued", "running"):
            return existing
        if existing and existing["status"] == "completed" and existing["quality"] == quality:
            return existing
        identifier = str(uuid4())
        payload = {
            "id": identifier, "capture_id": sparse_job["capture_id"],
            "sparse_id": sparse_job["id"], "quality": quality,
            "status": "queued", "stage": "Waiting for GPU worker",
            "progress": 0, "metrics": None, "error": None,
            "created_at": timestamp(), "updated_at": timestamp(),
        }
        with database(db_path) as db:
            db.execute(
                "INSERT INTO dense_jobs(id, capture_id, sparse_id, payload) VALUES (?,?,?,?)",
                (identifier, sparse_job["capture_id"], sparse_job["id"], json.dumps(payload)),
            )
        # Shared executor ensures SfM and dense jobs cannot compete for one RTX 3050.
        EXECUTOR.submit(process_dense_job, db_path, assets_root, sparse_job, identifier, quality)
        return payload
