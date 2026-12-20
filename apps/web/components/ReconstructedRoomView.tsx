"use client";

import { Canvas } from "@react-three/fiber";
import { Grid, Html, OrbitControls, useGLTF } from "@react-three/drei";
import { Suspense, useMemo } from "react";
import { Box3, Group, Vector3 } from "three";

const API = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

function ScaledImportedModel({url}:{url:string}) {
  const gltf = useGLTF(url);
  const {object, offset, scale} = useMemo(()=>{
    const object = gltf.scene.clone(true) as Group;
    const box = new Box3().setFromObject(object);
    const center = box.getCenter(new Vector3());
    const size = box.getSize(new Vector3());
    const span = Math.max(size.x, size.y, size.z, 0.0001);
    return {
      object,
      offset: [-center.x, -center.y, -center.z] as [number,number,number],
      scale: 5.2/span,
    };
  },[gltf.scene]);
  return <group scale={scale}>
    <primitive object={object} position={offset}/>
  </group>;
}

function ImportCanvas({denseId}:{denseId:string}) {
  return <div className="mesh-viewport">
    <Canvas camera={{position:[8,6,9],fov:50}} shadows>
      <color attach="background" args={["#e8eef7"]}/>
      <ambientLight intensity={1.7}/>
      <directionalLight position={[6,9,4]} intensity={2.1}/>
      <Suspense fallback={<Html center><div className="mesh-loading">Loading reconstructed GLB…</div></Html>}>
        <ScaledImportedModel url={API + "/dense/" + denseId + "/mesh.glb"}/>
      </Suspense>
      <Grid infiniteGrid cellSize={1} sectionSize={5} fadeDistance={22} sectionColor="#b2c4da" cellColor="#d4deea"/>
      <OrbitControls makeDefault minDistance={1} maxDistance={25}/>
    </Canvas>
    <div className="mesh-caption">Actual reconstructed geometry · View only · Coordinates normalized for display</div>
  </div>;
}

export default function ReconstructedRoomView({
  denseId, onClose, compact=false,
}:{denseId:string;onClose?:()=>void;compact?:boolean}) {
  return <section className={"mesh-card" + (compact?" mesh-card-compact":"")}>
    <div className="mesh-top">
      <div>
        <div className="eyebrow">3D RECONSTRUCTION / PHASE 5</div>
        <h3>Reconstructed room reference</h3>
        <p className="muted">Explore the surface generated from your own room photos or walkthrough.</p>
      </div>
      <div className="mesh-buttons">
        <a href={API + "/dense/" + denseId + "/mesh.glb"} download="reconstructed-room.glb">Download GLB</a>
        {onClose&&<button onClick={onClose}>Back to manual editor</button>}
      </div>
    </div>
    <ImportCanvas denseId={denseId}/>
    <div className="mesh-help">The model has arbitrary scale and axes. It is a viewable approximation, not a measured editable floor plan. Automatic wall detection, floor calibration and placement on reconstructed surfaces are Phase 6 work.</div>
  </section>;
}
