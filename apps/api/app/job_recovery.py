"""Recover interrupted local reconstruction work on API process startup.

The application intentionally runs one local FastAPI worker. Jobs are backed by
SQLite but processing uses in-memory ThreadPoolExecutor tasks. After a process
restart, old queued/running entries have no surviving worker and must be marked
failed instead of promising perpetual progress.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3

TABLES = (
    ("reconstructions", "status"),
    ("dense_jobs", "status"),
    ("room_analyses", "status"),
    ("single_view_jobs", "status"),
    ("neural_jobs", "status"),
    ("neural_jobs", "analysis_status"),
)


def recover_interrupted_jobs(db_path: str) -> dict[str, int]:
    if not Path(db_path).is_file():
        return {}
    now = datetime.now(timezone.utc).isoformat()
    recovered: dict[str, int] = {}
    with sqlite3.connect(db_path, timeout=30) as db:
        existing = {
            row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for table, field in TABLES:
            if table not in existing:
                continue
            count = 0
            records = db.execute(f"SELECT id,payload FROM {table}").fetchall()
            for job_id, payload in records:
                try:
                    job = json.loads(payload)
                except (TypeError, ValueError):
                    continue
                if job.get(field) not in ("queued", "running"):
                    continue
                job[field] = "failed"
                if field == "analysis_status":
                    job["analysis_error"] = "Processing was interrupted by a local API restart. Run analysis again."
                    job["analysis_stage"] = "Interrupted on restart"
                else:
                    job["error"] = "Processing was interrupted by a local API restart. Retry the job."
                    job["stage"] = "Interrupted on restart"
                job["updated_at"] = now
                db.execute(
                    f"UPDATE {table} SET payload=? WHERE id=?",
                    (json.dumps(job), job_id),
                )
                count += 1
            if count:
                recovered[f"{table}.{field}"] = count
    return recovered
