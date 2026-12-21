"use client";

import { Canvas, type ThreeEvent } from "@react-three/fiber";
import { Grid, Html, Line, OrbitControls, useGLTF } from "@react-three/drei";
import { Suspense, useMemo } from "react";
import { Box3, Group, Vector3 } from "three";

const API = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
export type Point3 = [number,number,number];
export type RoomPlane = {
  id:number;normal:Point3;center:Point3;corners:Point3[];
  support_points:number;area_units2:number;mean_plane_residual:number;
};

function ScaledImportedModel({
  url, onPickPoint, pickedPoints=[], selectedPlane=null,
}:{
  url:string;
  onPickPoint?:(point:Point3)=>void;
  pickedPoints?:Point3[];
  selectedPlane?:RoomPlane|null;
}){
  const gltf = useGLTF(url);
  const {object,offset,scale} = useMemo(()=>{
    const object = gltf.scene.clone(true) as Group;
    const box = new Box3().setFromObject(object);
    const center = box.getCenter(new Vector3());
    const size = box.getSize(new Vector3());
    const span = Math.max(size.x,size.y,size.z,0.0001);
    return {
      object,
      offset:[-center.x,-center.y,-center.z] as Point3,
      scale:5.2/span,
    };
  },[gltf.scene]);
  const display = (point:Point3):Point3=>[
    (point[0]+offset[0])*scale,
    (point[1]+offset[1])*scale,
    (point[2]+offset[2])*scale,
  ];
  const click=(event:ThreeEvent<MouseEvent>)=>{
    if(!onPickPoint)return;
    event.stopPropagation();
    const xyz:Point3=[
      event.point.x/scale-offset[0],
      event.point.y/scale-offset[1],
      event.point.z/scale-offset[2],
    ];
    if(xyz.every(Number.isFinite))onPickPoint(xyz);
  };
  return <>
    <group scale={scale}>
      <primitive object={object} position={offset} onClick={click}/>
    </group>
    {pickedPoints.map((point,i)=><mesh key={"ref-"+i} position={display(point)}>
      <sphereGeometry args={[.09,12,12]}/>
      <meshBasicMaterial color={i===0?"#2B73D6":"#EF9D37"} depthTest={false}/>
    </mesh>)}
    {selectedPlane&&selectedPlane.corners.length===4&&
      <Line
        points={[...selectedPlane.corners,selectedPlane.corners[0]].map(display)}
        color="#F9A341" lineWidth={3} depthTest={false}
      />
    }
  </>;
}

function ImportCanvas({
  denseId,onPickPoint,pickedPoints=[],selectedPlane=null,modelKind="dense",
}:{
  denseId:string;modelKind?:"dense"|"neural";onPickPoint?:(p:Point3)=>void;
  pickedPoints?:Point3[];selectedPlane?:RoomPlane|null;
}){
  return <div className="mesh-viewport">
    <Canvas camera={{position:[8,6,9],fov:50}} shadows>
      <color attach="background" args={["#e8eef7"]}/>
      <ambientLight intensity={1.7}/>
      <directionalLight position={[6,9,4]} intensity={2.1}/>
      <Suspense fallback={<Html center><div className="mesh-loading">Loading reconstructed GLB…</div></Html>}>
        <ScaledImportedModel
          url={API+"/"+modelKind+"/"+denseId+"/mesh.glb"}
          onPickPoint={onPickPoint}
          pickedPoints={pickedPoints}
          selectedPlane={selectedPlane}
        />
      </Suspense>
      <Grid infiniteGrid cellSize={1} sectionSize={5} fadeDistance={22}
        sectionColor="#b2c4da" cellColor="#d4deea"/>
      <OrbitControls makeDefault minDistance={1} maxDistance={25}/>
    </Canvas>
    <div className="mesh-caption">
      {onPickPoint
        ?"Click two visible points for scale · Orange outline = selected plane · Drag to orbit"
        :"Reconstructed geometry · Orbit and zoom · Coordinates normalized for display"}
    </div>
  </div>;
}

export default function ReconstructedRoomView({
  denseId,onClose,compact=false,onPickPoint,pickedPoints=[],selectedPlane=null,modelKind="dense",
}:{
  denseId:string;onClose?:()=>void;compact?:boolean;modelKind?:"dense"|"neural";
  onPickPoint?:(p:Point3)=>void;pickedPoints?:Point3[];
  selectedPlane?:RoomPlane|null;
}){
  return <section className={"mesh-card"+(compact?" mesh-card-compact":"")}>
    <div className="mesh-top">
      <div>
        <div className="eyebrow">3D RECONSTRUCTION / ROOM REFERENCE</div>
        <h3>{onPickPoint?"Select a real-world distance":"Reconstructed room reference"}</h3>
        <p className="muted">
          {onPickPoint
            ?"Click two points on a wall, floor or object whose physical separation you know."
            :"Inspect the 3D surface reconstructed from your room capture."}
        </p>
      </div>
      <div className="mesh-buttons">
        <a href={API+"/"+modelKind+"/"+denseId+"/mesh.glb"} download="reconstructed-room.glb">Download GLB</a>
        {onClose&&<button onClick={onClose}>Back to manual editor</button>}
      </div>
    </div>
    <ImportCanvas denseId={denseId} modelKind={modelKind} onPickPoint={onPickPoint}
      pickedPoints={pickedPoints} selectedPlane={selectedPlane}/>
    <div className="mesh-help">
      Space Sync keeps reconstruction coordinates separate from editable room measurements.
      Calibration requires your own measured reference. A rectangular layout is an approximation,
      not a textured or independently measured floor plan.
    </div>
  </section>;
}
