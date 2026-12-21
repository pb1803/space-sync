"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls, useGLTF } from "@react-three/drei";
import { Box3, Group, Vector3 } from "three";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");

type Job = {
  id:string;frame_index:number;
  status:"queued"|"running"|"completed"|"failed";
  stage:string;progress:number;error:string|null;
  metrics:null|{mode:string;model_id:string;compute_device:string;vertices:number;triangles:number;note:string};
};
type Capabilities={available:boolean;model:string;first_run_download:boolean;note:string};

function TexturedRelief({url}:{url:string}){
  const gltf=useGLTF(url);
  const scene = gltf.scene.clone(true) as Group;
  const bounds = new Box3().setFromObject(scene);
  const center = bounds.getCenter(new Vector3());
  const size = bounds.getSize(new Vector3());
  const scale = 5/Math.max(size.x,size.y,size.z,.01);
  return <group scale={scale}>
    <primitive object={scene} position={[-center.x,-center.y,-center.z]}/>
  </group>;
}

function ReliefViewer({jobId}:{jobId:string}){
  return <div className="single-photo-viewport">
    <Canvas camera={{position:[0,.2,7],fov:47}}>
      <color attach="background" args={["#ecf1f8"]}/>
      <ambientLight intensity={2}/>
      <directionalLight position={[2,3,6]} intensity={1.4}/>
      <Suspense fallback={<Html center><span className="mesh-loading">Opening model…</span></Html>}>
        <TexturedRelief url={API+"/single-view/"+jobId+"/mesh.glb"}/>
      </Suspense>
      <OrbitControls makeDefault minDistance={1} maxDistance={14} enablePan/>
    </Canvas>
    <div className="mesh-caption">Orbit / zoom · Photo-textured depth relief · The hidden side is not reconstructed</div>
  </div>;
}

export default function SinglePhotoPanel({captureId,frames}:{captureId:string;frames:Array<{filename:string;preview_url:string}>}){
  const [frameIndex,setFrameIndex]=useState(0);
  const [cap,setCap]=useState<Capabilities|null>(null);
  const [job,setJob]=useState<Job|null>(null);
  const [error,setError]=useState("");
  const [requesting,setRequesting]=useState(false);
  const lastId=useRef("");

  useEffect(()=>{
    let active=true;
    setFrameIndex(0);setCap(null);setJob(null);setError("");
    void fetch(API+"/single-view/capabilities")
      .then(r=>r.ok?r.json():null).then((value:Capabilities|null)=>{if(active)setCap(value);})
      .catch(()=>{if(active)setCap(null);});
    return ()=>{active=false;};
  },[captureId]);

  useEffect(()=>{
    let active=true;
    setJob(null);setError("");
    void fetch(API+"/captures/"+captureId+"/single-view?frame_index="+frameIndex)
      .then(r=>r.ok?r.json():null).then((value:Job|null)=>{if(active)setJob(value);})
      .catch(()=>{});
    return ()=>{active=false;};
  },[captureId,frameIndex]);

  useEffect(()=>{
    if(!job||!["running","queued"].includes(job.status))return;
    const timer=setInterval(()=>{
      void fetch(API+"/single-view/"+job.id,{cache:"no-store"})
        .then(r=>r.ok?r.json():Promise.reject(new Error("Job status unavailable")))
        .then((value:Job)=>{if(value.id===job.id)setJob(value);})
        .catch(()=>setError("Could not reach the local reconstruction worker."));
    },1800);
    return ()=>clearInterval(timer);
  },[job?.id,job?.status]);

  async function generate(){
    if(requesting)return;
    setRequesting(true);setError("");
    try{
      const response=await fetch(API+"/captures/"+captureId+"/single-view?frame_index="+frameIndex,{
        method:"POST",
      });
      const value=await response.json();
      if(!response.ok)throw Error(typeof value?.detail==="string"?value.detail:"Depth job did not start");
      setJob(value as Job);
    }catch(e){setError(e instanceof Error?e.message:"Single-view processing failed");}
    finally{setRequesting(false);}
  }

  const waiting=job?.status==="queued"||job?.status==="running";
  return <section className="single-photo-panel">
    <div className="eyebrow">NEW / SINGLE-PHOTO AI PATH</div>
    <div className="single-photo-title">
      <div><h3>Build a 3D view from one photo</h3>
        <p className="muted">A local depth model estimates near and far surfaces and builds an image-textured 2.5D relief. It does not need COLMAP or multiple registered cameras.</p></div>
      <span className={"connection "+(cap?.available?"online":"offline")}>{cap?.available?"Local AI installed":"AI packages not installed"}</span>
    </div>
    <div className="single-photo-actions">
      <label className="input-label">Source photo
        <select value={frameIndex} onChange={e=>setFrameIndex(Number(e.target.value))}>
          {frames.map((f,i)=><option key={f.filename} value={i}>Frame {i+1}</option>)}
        </select>
      </label>
      <button className="primary" disabled={!cap?.available||waiting||requesting} onClick={()=>void generate()}>
        {waiting?"Generating relative depth…":requesting?"Starting…":job?.status==="completed"?"Open saved AI view":"Generate photo-based 3D view"}
      </button>
    </div>
    {cap?.available===false&&<p className="sfm-help">
      Optional model installation in your API virtual environment:
      <code> .\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt</code>.
      The pretrained Depth Anything V2 Small weights are downloaded once, then inference runs locally.
    </p>}
    {waiting&&<div className="sfm-job">
      <div className="sfm-status"><strong>{job.stage}</strong><span>{job.progress}%</span></div>
      <div className="progress-track"><div style={{width:job.progress+"%"}}/></div>
    </div>}
    {(error||job?.status==="failed")&&<p role="alert" className="error-msg">{error||job?.error||"Model generation failed"}</p>}
    {job?.status==="completed"&&<div className="single-photo-results">
      <div className="sfm-metrics">
        <div><strong>{job.metrics?.vertices?.toLocaleString()??"—"}</strong><span>Depth mesh vertices</span></div>
        <div><strong>{job.metrics?.triangles?.toLocaleString()??"—"}</strong><span>Visible surface triangles</span></div>
        <div><strong>{job.metrics?.compute_device??"—"}</strong><span>Inference device</span></div>
      </div>
      <ReliefViewer jobId={job.id}/>
      <div className="single-photo-exports">
        <div><strong>Predicted relative depth</strong>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img alt="Color-coded relative depth estimate, not a physical distance map"
            src={API+"/single-view/"+job.id+"/depth-preview.jpg"}/></div>
        <a href={API+"/single-view/"+job.id+"/mesh.glb"} download="single-photo-view.glb">
          Download 2.5D GLB
        </a>
      </div>
    </div>}
    <div className="sfm-help">
      <strong>What this creates:</strong> a navigable, photo-textured surface of what the image sees.
      <strong> What it cannot create:</strong> the unseen walls, exact furniture backs, accurate floor plan or meter-accurate room size.
      For a full room, capture multiple overlapping views while moving around the space.
    </div>
  </section>;
}
