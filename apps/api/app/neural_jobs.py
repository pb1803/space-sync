"""Local DA3 reconstruction and room-understanding jobs.

Both neural inference and RANSAC plane analysis share the existing single
in-process executor. No distributed/multi-user claims are made.
"""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4
import json
import sqlite3

from .reconstruction_jobs import EXECUTOR, SCHEDULE_LOCK, timestamp
from .neural_geometry import generate_neural_scene
from .room_understanding import analyze_dense_cloud


def database(db_path:str):
    db=sqlite3.connect(db_path,timeout=30)
    db.execute(
        "CREATE TABLE IF NOT EXISTS neural_jobs "
        "(id TEXT PRIMARY KEY,capture_id TEXT NOT NULL,payload TEXT NOT NULL)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS neural_capture ON neural_jobs(capture_id)")
    return db


def get_job(db_path:str, identifier:str) -> dict|None:
    with database(db_path) as db:
        row=db.execute("SELECT payload FROM neural_jobs WHERE id=?",(identifier,)).fetchone()
    return json.loads(row[0]) if row else None


def latest_job(db_path:str,capture_id:str) -> dict|None:
    with database(db_path) as db:
        row=db.execute("SELECT payload FROM neural_jobs WHERE capture_id=? ORDER BY rowid DESC LIMIT 1",
                       (capture_id,)).fetchone()
    return json.loads(row[0]) if row else None


def active_for_capture(db_path:str,capture_id:str) -> bool:
    with database(db_path) as db:
        rows=db.execute("SELECT payload FROM neural_jobs WHERE capture_id=?",(capture_id,)).fetchall()
    return any(
        json.loads(x[0]).get("status") in ("queued","running")
        or json.loads(x[0]).get("analysis_status") in ("queued","running")
        for x in rows
    )


def update(db_path:str,job_id:str,**fields):
    with database(db_path) as db:
        row=db.execute("SELECT payload FROM neural_jobs WHERE id=?",(job_id,)).fetchone()
        if row is None:raise RuntimeError("Neural job no longer exists")
        record=json.loads(row[0])
        record.update(fields)
        record["updated_at"]=timestamp()
        db.execute("UPDATE neural_jobs SET payload=? WHERE id=?",(json.dumps(record),job_id))
    return record


def job_dir(root:Path,job:dict) -> Path:
    return root/job["capture_id"]/"neural"/job["id"]


def process(db_path:str,root:Path,capture:dict,job_id:str,model:str,resolution:int,indices:list[int]):
    try:
        update(db_path,job_id,status="running",stage="Loading DA3 inference worker",progress=3)
        images=[root/capture["id"]/capture["frames"][i]["filename"] for i in indices]
        result=generate_neural_scene(
            images,job_dir(root,{"capture_id":capture["id"],"id":job_id}),
            model,resolution,
            lambda name,n:update(db_path,job_id,stage=name,progress=n),
        )
        update(db_path,job_id,status="completed",stage="Observed scene ready",
               progress=100,metrics=result)
        # Automatically estimate an editable structural draft; a failure to
        # detect floor planes must NOT erase the viewable reconstructed model.
        analyze(db_path,root,job_id)
    except Exception as exc:
        update(db_path,job_id,status="failed",stage="Neural scene generation failed",
               error=str(exc)[:1500])


def enqueue(db_path:str,root:Path,capture:dict,model:str,resolution:int,indices:list[int]) -> dict:
    if len(set(indices))!=len(indices) or any(not 0<=i<len(capture["frames"]) for i in indices):
        raise ValueError("Invalid or repeated frame indices")
    with SCHEDULE_LOCK:
        previous=latest_job(db_path,capture["id"])
        if previous and previous["status"] in ("queued","running"):
            return previous
        if previous and previous["status"]=="completed" and previous["model"]==model and previous["indices"]==indices and previous["resolution"]==resolution:
            return previous
        job_id=str(uuid4())
        job={
            "id":job_id,"capture_id":capture["id"],"model":model,
            "resolution":resolution,"indices":indices,
            "status":"queued","stage":"Queued for DA3 GPU worker","progress":0,
            "metrics":None,"error":None,
            "analysis_status":"not_started","analysis_stage":"",
            "analysis_progress":0,"analysis_error":None,"plane_count":None,
            "created_at":timestamp(),"updated_at":timestamp(),
        }
        with database(db_path) as db:
            db.execute("INSERT INTO neural_jobs(id,capture_id,payload) VALUES(?,?,?)",
                       (job_id,capture["id"],json.dumps(job)))
        EXECUTOR.submit(process,db_path,root,capture,job_id,model,resolution,indices)
        return job


def analyze(db_path:str,root:Path,job_id:str):
    record=get_job(db_path,job_id)
    if not record or record["status"]!="completed":return
    path=job_dir(root,record)
    try:
        update(db_path,job_id,analysis_status="running",
               analysis_stage="Reading neural 3D point cloud",analysis_progress=7)
        def progress(name,n):
            update(db_path,job_id,analysis_stage=name,analysis_progress=n)
        data=analyze_dense_cloud(
            path/"predicted-cloud.ply",path/"room-analysis.json",progress,
        )
        update(db_path,job_id,analysis_status="completed",
               analysis_stage="Candidate planes ready",analysis_progress=100,
               plane_count=len(data["planes"]))
    except Exception as exc:
        update(db_path,job_id,analysis_status="failed",
               analysis_stage="Plane analysis failed",analysis_error=str(exc)[:1400])


def enqueue_analysis(db_path:str,root:Path,job_id:str):
    with SCHEDULE_LOCK:
        record=get_job(db_path,job_id)
        if not record or record["status"]!="completed":
            raise ValueError("Generate neural geometry before analyzing room planes")
        if record.get("analysis_status") in ("queued","running","completed"):
            return record
        record=update(db_path,job_id,analysis_status="queued",
                      analysis_stage="Waiting for geometry analysis",analysis_progress=0)
        EXECUTOR.submit(analyze,db_path,root,job_id)
        return record
