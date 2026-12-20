from uuid import UUID, uuid4
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import json
import os
import sqlite3

app = FastAPI(title="Space Sync API", version="0.2.0")
DB_PATH = os.environ.get("SPACE_SYNC_DB", "space_sync.sqlite3")

class RoomCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    width: float = Field(gt=0, le=20)
    length: float = Field(gt=0, le=20)
    height: float = Field(gt=0, le=20)

class Room(RoomCreate):
    id: UUID

def connect():
    db = sqlite3.connect(DB_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS rooms (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    return db

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/rooms", response_model=Room, status_code=201)
def create_room(data: RoomCreate):
    room = Room(id=uuid4(), **data.model_dump())
    with connect() as db:
        db.execute("INSERT INTO rooms VALUES (?, ?)", (str(room.id), room.model_dump_json()))
    return room

@app.get("/rooms", response_model=list[Room])
def list_rooms():
    with connect() as db:
        rows = db.execute("SELECT payload FROM rooms ORDER BY rowid DESC").fetchall()
    return [Room.model_validate_json(row[0]) for row in rows]

@app.get("/rooms/{room_id}", response_model=Room)
def get_room(room_id: UUID):
    with connect() as db:
        row = db.execute("SELECT payload FROM rooms WHERE id = ?", (str(room_id),)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Room not found")
    return Room.model_validate_json(row[0])

@app.delete("/rooms/{room_id}", status_code=204)
def delete_room(room_id: UUID):
    with connect() as db:
        result = db.execute("DELETE FROM rooms WHERE id = ?", (str(room_id),))
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="Room not found")
