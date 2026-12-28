"use client";

import {useEffect,useState} from "react";
import ReconstructedRoomView from "./ReconstructedRoomView";
import type {Layout} from "../lib/room";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");

type Job={
  id:string;model:"small"|"base";
  status:"queued"|"running"|"completed"|"failed";
  stage:string;progress:number;error:string|null;
  analysis_status?:"not_started"|"queued"|"running"|"completed"|"failed";
  analysis_error?:string|null;
  metrics:null|{input_views:number;observed_vertices:number;visible_triangles:number;
    inference_batches?:number;max_alignment_error?:number;
    median_view_reprojection_px?:number|null;
    device:string;cuda_peak_reserved_mib:number|null;inference_and_export_seconds:number;};
};
type Capabilities={available:boolean};
type Frame={filename:string;preview_url:string};

export default function NeuralReconstructionPanel({
  captureId,frames,onApplyRoom,
}:{
  captureId:string;frames:Frame[];onApplyRoom?:(room:Layout)=>void;
}){
  const [cap,setCap]=useState<Capabilities|null>(null);
  const [job,setJob]=useState<Job|null>(null);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const [model,setModel]=useState<"small"|"base">("small");
  const [resolution,setResolution]=useState(336);
  const [width,setWidth]=useState(4);
  const [length,setLength]=useState(5);
  const [height,setHeight]=useState(2.8);

  useEffect(()=>{
    let alive=true;
    setError("");setJob(null);setCap(null);
    void Promise.all([
      fetch(API+"/neural/capabilities").then(r=>r.ok?r.json():null).catch(()=>null),
      fetch(API+"/captures/"+captureId+"/neural").then(r=>r.ok?r.json():null).catch(()=>null),
    ]).then(([capability,previous]:[Capabilities|null,Job|null])=>{
      if(alive){setCap(capability);setJob(previous);}
    });
    return ()=>{alive=false;};
  },[captureId]);

  useEffect(()=>{
    if(!job || (job.status==="failed" || (
      job.status==="completed" &&
      ["completed","failed"].includes(job.analysis_status??"not_started")
    )))return;
    let active=true;
    const timer=setInterval(()=>{
      void fetch(API+"/neural/"+job.id,{cache:"no-store"})
        .then(r=>r.ok?r.json():Promise.reject(Error("API unavailable")))
        .then((value:Job)=>{if(active)setJob(value);})
        .catch(()=>{if(active)setError("Connection lost. Check the local API terminal.");});
    },2000);
    return ()=>{active=false;clearInterval(timer);};
  },[job?.id,job?.status,job?.analysis_status]);

  async function generate(){
    if(busy)return;
    setBusy(true);setError("");
    try{
      const params=new URLSearchParams({model,resolution:String(resolution)});
      const r=await fetch(API+"/captures/"+captureId+"/neural?"+params,{method:"POST"});
      const data=await r.json();
      if(!r.ok)throw Error(data?.detail||"Could not start reconstruction");
      setJob(data as Job);
    }catch(e){setError(e instanceof Error?e.message:"Reconstruction failed");}
    finally{setBusy(false);}
  }

  async function openEditor(){
    if(!job||busy)return;
    setBusy(true);setError("");
    try{
      const r=await fetch(API+"/neural/"+job.id+"/quick-room",{
        method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({width,length,height}),
      });
      const data=await r.json();
      if(!r.ok)throw Error(data?.detail||"Could not create a room layout");
      onApplyRoom?.(data.proposal as Layout);
    }catch(e){setError(e instanceof Error?e.message:"Room layout failed");}
    finally{setBusy(false);}
  }

  const generating=job?.status==="queued"||job?.status==="running";
  const analyzing=job?.status==="completed"&&
    ["queued","running","not_started"].includes(job.analysis_status??"not_started");

  return <section className="neural-panel" aria-label="Photo to 3D room">
    <div className="eyebrow">02 / BUILD YOUR ROOM</div>
    <div className="sfm-head">
      <div>
        <h3>Turn these photos into a 3D room</h3>
        <p className="muted">
          We use your {frames.length} photos to recover visible room surfaces.
          You can then create a room layout and arrange furniture.
        </p>
      </div>
    </div>

    {!cap?.available&&<p className="sfm-help">
      Local 3D model setup is required once on this laptop.
      See <a href="https://github.com/pb1803/space-sync/blob/main/docs/hybrid-neural-pipeline.md"
        target="_blank" rel="noreferrer">the Windows setup guide</a>.
      No photos are sent to an external inference API.
    </p>}

    <button className="primary" disabled={!cap?.available||busy||generating}
      onClick={()=>void generate()}>
      {busy?"Starting…":generating?"Generating your room…":
        job?.status==="completed"?"Rebuild 3D room":"Generate 3D room"}
    </button>

    <details className="neural-advanced">
      <summary>Advanced model settings</summary>
      <div className="neural-controls">
        <label className="input-label">Local model
          <select value={model} disabled={generating}
            onChange={e=>setModel(e.target.value as "small"|"base")}>
            <option value="small">Depth Anything 3 Small</option>
            <option value="base">Depth Anything 3 Base</option>
          </select>
        </label>
        <label className="input-label">Detail level
          <select value={resolution} disabled={generating}
            onChange={e=>setResolution(Number(e.target.value))}>
            <option value={336}>Low memory (recommended)</option>
            <option value={392}>Balanced</option>
            <option value={448}>Higher resolution</option>
          </select>
        </label>
      </div>
    </details>

    {job&&<div className="sfm-job" role="status">
      <div className="sfm-status"><strong>{job.stage}</strong><span>{job.progress}%</span></div>
      <div className="progress-track"><div style={{width:job.progress+"%"}}/></div>
      {job.status==="failed"&&<p className="error-msg">{job.error}</p>}
    </div>}

    {job?.status==="completed"&&job.metrics&&<>
      <div className="neural-result-head">
        <strong>3D room preview</strong>
        <span className="muted">{job.metrics.input_views} photos · {job.metrics.inference_batches??1} processing groups</span>
      </div>
      <ReconstructedRoomView denseId={job.id} modelKind="neural" compact/>
      <p className="sfm-help">
        This preview contains estimated visible surfaces. Unseen walls and exact
        measurements may be missing. Inspect the model before arranging furniture.
      </p>

      <div className="neural-room-dimensions">
        <h4>03 / Room dimensions</h4>
        <p className="muted">Enter approximate dimensions in meters. These are your estimates—not measurements automatically recovered from photos.</p>
        <div className="neural-dims-row">
          <label>Width <input type="number" min="1" max="20" step=".1"
            value={width} onChange={e=>setWidth(Number(e.target.value))}/></label>
          <label>Length <input type="number" min="1" max="20" step=".1"
            value={length} onChange={e=>setLength(Number(e.target.value))}/></label>
          <label>Height <input type="number" min="1" max="20" step=".1"
            value={height} onChange={e=>setHeight(Number(e.target.value))}/></label>
        </div>
        <button className="primary" onClick={()=>void openEditor()}
          disabled={busy||analyzing||job.analysis_status!=="completed"||
            [width,length,height].some(v=>!Number.isFinite(v)||v<1||v>20)}>
          {analyzing?"Preparing room layout…":"Open 3D room studio"}
        </button>
        {job.analysis_status==="failed"&&<div className="error-msg">
          <p>Could not identify a reliable floor: {job.analysis_error||"insufficient surface geometry"}.</p>
          <p>We can still open a manually sized room, but it will not be represented as an automatically reconstructed room.</p>
          <button onClick={()=>onApplyRoom?.({
            name:"Manual room layout",width,length,height,items:[],
          })} disabled={busy||
            [width,length,height].some(v=>!Number.isFinite(v)||v<1||v>20)}>
            Open manual room editor
          </button>
        </div>}
      </div>
      <details className="neural-advanced">
        <summary>Technical details and calibration</summary>
        <p className="muted">
          {job.metrics.observed_vertices.toLocaleString()} reconstructed points;
          {" "}{job.metrics.visible_triangles.toLocaleString()} visible triangles;
          {" "}{job.metrics.device} inference;
          {" "}{job.metrics.inference_and_export_seconds}s processing.
          Batch alignment error: {job.metrics.max_alignment_error??"not measured"}.
          Estimated depth/pose reprojection median:
          {job.metrics.median_view_reprojection_px===null||job.metrics.median_view_reprojection_px===undefined
            ?" not measured":` ${job.metrics.median_view_reprojection_px}px`}.
        </p>
        <a href={API+"/neural/"+job.id+"/point-cloud.ply"} download="room-scan.ply">
          Export point cloud
        </a>
        <p className="muted">
          For precise scale, use measured reference points and floor confirmation in
          the advanced room calibration workflow.
        </p>
      </details>
    </>}
    {error&&<p className="error-msg" role="alert">{error}</p>}
  </section>;
}
