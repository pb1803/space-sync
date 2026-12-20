from fastapi.testclient import TestClient
from app.main import app, rooms

client = TestClient(app)

def setup_function():
    rooms.clear()

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_room_lifecycle():
    created = client.post("/rooms", json={"name": "Bedroom", "width": 4, "length": 5, "height": 3})
    assert created.status_code == 201
    room = created.json()
    assert client.get(f"/rooms/{room['id']}").json() == room
    assert len(client.get("/rooms").json()) == 1

def test_invalid_dimensions():
    assert client.post("/rooms", json={"name": "Bad", "width": -1, "length": 5, "height": 3}).status_code == 422
