"""Persisted model jobs cannot remain running after their executor dies."""
import json
import sqlite3
from uuid import uuid4

from fastapi.testclient import TestClient

from app import job_recovery, main, neural_jobs, reconstruction_jobs


def test_interrupts_stale_neural_and_sparse_jobs(tmp_path):
    path=str(tmp_path/"jobs.sqlite3")
    capture=str(uuid4())
    job=str(uuid4())
    with neural_jobs.database(path) as db:
        db.execute(
            "INSERT INTO neural_jobs(id,capture_id,payload) VALUES (?,?,?)",
            (job,capture,json.dumps({
                "id":job,"capture_id":capture,"status":"running",
                "analysis_status":"queued","updated_at":"before",
            })),
        )
    with reconstruction_jobs.database(path) as db:
        db.execute(
            "INSERT INTO reconstructions(id,capture_id,payload) VALUES (?,?,?)",
            (str(uuid4()),capture,json.dumps({"status":"queued","error":None})),
        )
    assert job_recovery.recover_interrupted_jobs(path)=={
        "reconstructions.status":1,
        "neural_jobs.status":1,
        "neural_jobs.analysis_status":1,
    }
    after=neural_jobs.get_job(path,job)
    assert after["status"]=="failed"
    assert "interrupted" in after["analysis_error"].lower()
    assert "interrupted" in after["error"].lower()
    assert job_recovery.recover_interrupted_jobs(path)=={}


def test_does_not_modify_successful_jobs_or_create_missing_database(tmp_path):
    missing=str(tmp_path/"missing.sqlite3")
    assert job_recovery.recover_interrupted_jobs(missing)=={}
    assert not (tmp_path/"missing.sqlite3").exists()
    db_path=str(tmp_path/"data.sqlite3")
    job_id=str(uuid4())
    with neural_jobs.database(db_path) as db:
        db.execute(
            "INSERT INTO neural_jobs(id,capture_id,payload) VALUES (?,?,?)",
            (job_id,str(uuid4()),json.dumps({
                "status":"completed","analysis_status":"failed","error":"original",
            })),
        )
    assert job_recovery.recover_interrupted_jobs(db_path)=={}
    assert neural_jobs.get_job(db_path,job_id)["error"]=="original"


def test_actual_fastapi_startup_recovers_pending_job(tmp_path,monkeypatch):
    path=str(tmp_path/"startup.sqlite3")
    monkeypatch.setattr(main,"DB_PATH",path)
    job_id=str(uuid4())
    with neural_jobs.database(path) as db:
        db.execute(
            "INSERT INTO neural_jobs(id,capture_id,payload) VALUES (?,?,?)",
            (job_id,str(uuid4()),json.dumps({"status":"running","analysis_status":"not_started"})),
        )
    with TestClient(main.app) as client:
        assert client.get("/health").status_code==200
    assert neural_jobs.get_job(path,job_id)["status"]=="failed"
