"""Server and browser must enforce the same room geometry constraints."""
from fastapi.testclient import TestClient

from app import main
from app.room_validation import overlaps,validate_room


client=TestClient(main.app)

def item(id,kind="sofa",x=0,z=0,rotation=0,y=0):
    return {"id":id,"kind":kind,"position":[x,y,z],"rotation":rotation}

def base(**kwargs):
    return {"name":"Validated room","width":5,"length":6,"height":3,**kwargs}


def test_accepts_non_overlapping_furniture(tmp_path,monkeypatch):
    monkeypatch.setattr(main,"DB_PATH",str(tmp_path/"rooms.db"))
    payload=base(items=[item("a",x=-1.3,z=-1.8),
                        item("b",kind="chair",x=1.5,z=1.5)])
    result=client.post("/rooms",json=payload)
    assert result.status_code==201,result.text


def test_rejects_crossing_walls_and_duplicate_ids(tmp_path,monkeypatch):
    monkeypatch.setattr(main,"DB_PATH",str(tmp_path/"rooms.db"))
    for payload in (
        base(items=[item("outside",x=2.4)]),
        base(items=[item("a"),item("a",kind="chair",x=1.5,z=1.5)]),
        base(items=[item("high",kind="cabinet")],height=1),
        base(items=[item("hover",y=1)]),
    ):
        response=client.post("/rooms",json=payload)
        assert response.status_code==422,response.text


def test_rejects_rotated_furniture_collisions_on_update(tmp_path,monkeypatch):
    monkeypatch.setattr(main,"DB_PATH",str(tmp_path/"rooms.db"))
    original=client.post("/rooms",json=base())
    assert original.status_code==201
    new=base(items=[
        item("sofa",kind="sofa",x=0,z=0,rotation=.7),
        item("table",kind="table",x=.2,z=.1,rotation=1.1),
    ])
    response=client.put(f"/rooms/{original.json()['id']}",json=new)
    assert response.status_code==422,response.text
    assert client.get(f"/rooms/{original.json()['id']}").json()["items"]==[]


def test_finite_coordinates_and_exact_touching():
    from types import SimpleNamespace
    a=SimpleNamespace(id="a",kind="table",position=(0,0,0),rotation=0)
    b=SimpleNamespace(id="b",kind="table",position=(1.3,0,0),rotation=0)
    assert not overlaps(a,b)
    b.position=(.5,0,0)
    assert overlaps(a,b)
