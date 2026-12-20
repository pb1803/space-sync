from uuid import UUID, uuid4
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Space Sync API", version="0.1.0")

class RoomCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    width: float = Field(gt=0, le=100)
    length: float = Field(gt=0, le=100)
    height: float = Field(gt=0, le=20)

class Room(RoomCreate):
    id: UUID

rooms: dict[UUID, Room] = {}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/rooms", response_model=Room, status_code=201)
def create_room(data: RoomCreate):
    room = Room(id=uuid4(), **data.model_dump())
    rooms[room.id] = room
    return room

@app.get("/rooms", response_model=list[Room])
def list_rooms():
    return list(rooms.values())

@app.get("/rooms/{room_id}", response_model=Room)
def get_room(room_id: UUID):
    if room_id not in rooms:
        raise HTTPException(status_code=404, detail="Room not found")
    return rooms[room_id]
