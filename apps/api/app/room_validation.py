"""Server-side room placement validation mirroring the Three.js editor.

Never rely solely on client checks for a persisted room. Uses 2D oriented
bounding boxes and the same geometric dimensions as web/lib/room.ts.
"""
from __future__ import annotations

import math

SIZES: dict[str, tuple[float,float,float]] = {
    "sofa":(2.1,.8,.85),
    "table":(1.3,.75,1.0),
    "bed":(1.9,.5,2.1),
    "chair":(.65,.9,.65),
    "cabinet":(1.2,1.7,.5),
}


def _corners(item) -> list[tuple[float,float]]:
    width,_,length=SIZES[item.kind]
    x,_,z=item.position
    c,s=math.cos(item.rotation),math.sin(item.rotation)
    return [
        (x+dx*c+dz*s,z-dx*s+dz*c)
        for dx in (-width/2,width/2)
        for dz in (-length/2,length/2)
    ]


def _projection(points: list[tuple[float,float]],axis:tuple[float,float]):
    vals=[x*axis[0]+z*axis[1] for x,z in points]
    return min(vals),max(vals)


def overlaps(left,right) -> bool:
    ac,bc=_corners(left),_corners(right)
    axes=[]
    for item in (left,right):
        c,s=math.cos(item.rotation),math.sin(item.rotation)
        axes.extend(((c,-s),(s,c)))
    for axis in axes:
        amin,amax=_projection(ac,axis)
        bmin,bmax=_projection(bc,axis)
        if min(amax,bmax)-max(amin,bmin)<=.02:
            return False
    return True


def validate_room(width:float,length:float,height:float,items:list) -> None:
    known=set()
    for item in items:
        if item.id in known:
            raise ValueError(f"Duplicate furniture id: {item.id}")
        known.add(item.id)
        if not all(math.isfinite(n) for n in (*item.position,item.rotation)):
            raise ValueError(f"Furniture {item.id} has invalid coordinates")
        if abs(item.position[1])>.02:
            raise ValueError(f"Furniture {item.id} must be positioned on the floor")
        if SIZES[item.kind][1]>height+.00001:
            raise ValueError(f"Furniture {item.id} is taller than the room")
        if any(abs(x)>width/2+1e-6 or abs(z)>length/2+1e-6
               for x,z in _corners(item)):
            raise ValueError(f"Furniture {item.id} intersects a room boundary")
    for i,item in enumerate(items):
        for other in items[i+1:]:
            if overlaps(item,other):
                raise ValueError(f"Furniture {item.id} overlaps furniture {other.id}")
