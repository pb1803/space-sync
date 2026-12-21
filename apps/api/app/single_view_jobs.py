"""SQLite-backed, serialized single-view local AI jobs.

Uploads and trained models are processed on the user's own machine.
The shared single worker avoids simultaneous COLMAP and PyTorch GPU contention.
"""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4
import json
import sqlite3

from .reconstruction_jobs import EXECUTOR, SCHEDULE_LOCK, timestamp
from .single_view import run_single_photo


def connect(db_path: str) -> sqlite3.Connection:
    db = sqlite3.connect(db_path, timeout=30)
    db.execute(
        "CREATE TABLE IF NOT EXISTS single_view_jobs "
        "(id TEXT PRIMARY KEY, capture_id TEXT NOT NULL, frame_index INTEGER NOT NULL, payload TEXT NOT NULL)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS single_view_capture ON single_view_jobs(capture_id)")
    return db


def get_job(db_path: str, job_id: str) -> dict | None:
    with connect(db_path) as db:
        record = db.execute(
            "SELECT payload FROM single_view_jobs WHERE id=?", (job_id,)
        ).fetchone()
    return json.loads(record[0]) if record else None


def latest(db_path: str, capture_id: str, frame_index: int) -> dict | None:
    with connect(db_path) as db:
        record = db.execute(
            "SELECT payload FROM single_view_jobs "
            "WHERE capture_id=? AND frame_index=? ORDER BY rowid DESC LIMIT 1",
            (capture_id, frame_index),
        ).fetchone()
    return json.loads(record[0]) if record else None


def active_for_capture(db_path: str, capture_id: str) -> bool:
    with connect(db_path) as db:
        records = db.execute(
            "SELECT payload FROM single_view_jobs WHERE capture_id=?", (capture_id,)
        ).fetchall()
    return any(json.loads(row[0])["status"] in ("queued", "running") for row in records)


def update(db_path: str, job_id: str, **values) -> dict:
    with connect(db_path) as db:
        record = db.execute(
            "SELECT payload FROM single_view_jobs WHERE id=?", (job_id,)
        ).fetchone()
        if record is None:
            raise ValueError("Single-view job not found")
        job = json.loads(record[0])
        job.update(values)
        job["updated_at"] = timestamp()
        db.execute(
            "UPDATE single_view_jobs SET payload=? WHERE id=?",
            (json.dumps(job), job_id),
        )
    return job


def worker(db_path: str, assets_root: Path, capture: dict, frame_index: int, job_id: str):
    job_dir = assets_root / capture["id"] / "single-view" / job_id
    try:
        update(db_path, job_id, status="running", stage="Preparing photograph", progress=4)
        source = assets_root / capture["id"] / capture["frames"][frame_index]["filename"]
        def progress(stage: str, percent: int) -> None:
            update(db_path, job_id, stage=stage, progress=percent)
        result = run_single_photo(source, job_dir, progress)
        update(db_path, job_id, status="completed", stage="View-ready model", progress=100, metrics=result)
    except Exception as exc:
        update(db_path, job_id, status="failed", stage="Single-view inference failed", error=str(exc)[:1300])


def queue(db_path: str, assets_root: Path, capture: dict, frame_index: int) -> dict:
    if not 0 <= frame_index < len(capture["frames"]):
        raise ValueError("Frame index is out of range")
    with SCHEDULE_LOCK:
        previous = latest(db_path, capture["id"], frame_index)
        if previous and previous["status"] in ("queued", "running", "completed"):
            return previous
        job_id = str(uuid4())
        job = {
            "id": job_id, "capture_id": capture["id"], "frame_index": frame_index,
            "status": "queued", "stage": "Waiting for local AI worker", "progress": 0,
            "metrics": None, "error": None,
            "created_at": timestamp(), "updated_at": timestamp(),
        }
        with connect(db_path) as db:
            db.execute(
                "INSERT INTO single_view_jobs(id,capture_id,frame_index,payload) VALUES(?,?,?,?)",
                (job_id, capture["id"], frame_index, json.dumps(job)),
            )
        EXECUTOR.submit(worker, db_path, assets_root, capture, frame_index, job_id)
        return job
