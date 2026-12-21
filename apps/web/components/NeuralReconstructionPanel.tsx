"use client";

import {useCallback,useEffect,useState} from "react";
import RoomUnderstandingPanel from "./RoomUnderstandingPanel";
import type {Layout} from "../lib/room";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");

type Job={
  id:string;model:"small"|"base";resolution:number;indices:number[];
  status:"queued"|"running"|"completed"|"failed";
  stage:string;progress:number;error:string|null;
  metrics:null|{input_views:number;observed_vertices:number;visible_triangles:number;
    device:string;cuda_peak_reserved_mib:number|null;inference_and_export_seconds:number;
    limitations:string[];layout_status:string;model:string;};
};
type Capabilities={available:boolean;max_interactive_views:number;models:Record<string,string>};
type Overlap={groups?:number[][];largest_group_size?:number;status:string};
type Frame={filename:string;preview_url:string};

export default function NeuralReconstructionPanel({
  captureId,frames,onApplyRoom,
}:{
  captureId:string;frames:Frame[];onApplyRoom?:(room:Layout)=>void;
}){
  const [cap,setCap]=useState<Capabilities|null>(null);
  const [model,setModel]=useState<"small"|"base">("small");
  const [resolution,setResolution]=useState(392);
  const [selected,setSelected]=useState<number[]>([]);
  const [job,setJob]=useState<Job|null>(null);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const [recommendation,setRecommendation]=useState("");

  useEffect(()=>{
    let valid=true;
    setSelected([]);setJob(null);setCap(null);setError("");setRecommendation("");
    void Promise.all([
      fetch(API+"/neural/capabilities").then(r=>r.ok?r.json():null).catch(()=>null),
      fetch(API+"/captures/"+captureId+"/neural").then(r=>r.ok?r.json():null).catch(()=>null),
      fetch(API+"/captures/"+captureId+"/overlap-report").then(r=>r.ok?r.json():null).catch(()=>null),
    ]).then(([info,previous,overlap]:[Capabilities|null,Job|null,Overlap|null])=>{
      if(!valid)return;
      setCap(info);
      if(previous){setJob(previous);setModel(previous.model);setResolution(previous.resolution);}
      const group=(overlap?.groups??[]).slice().sort((a,b)=>b.length-a.length)[0];
      const recommended=group?.slice(0,4)??frames.slice(0,4).map((_,i)=>i);
      setSelected(previous?.indices??recommended);
      if(group?.length&&group.length<frames.length){
        setRecommendation(
          "Your photos contain disconnected overlap groups. We preselected views from the largest connected group. More camera movement and intermediate photos are needed for an entire room."
        );
      }
    });
    return ()=>{valid=false;};
  },[captureId,frames]);

  const refresh=useCallback(async(jobId:string)=>{
    try{
      const res=await fetch(API+"/neural/"+jobId,{cache:"no-store"});
      if(!res.ok)throw Error("Model job is unavailable");
      const value:Job=await res.json();
      if(value.captureId!==captureId && !value.id)return;
      setJob(value);
    }catch{setError("Cannot reach DA3 job status on your local FastAPI server.");}
  },[captureId]);

  useEffect(()=>{
    if(!job||!["queued","running"].includes(job.status))return;
    const timer=setInterval(()=>void refresh(job.id),1800);
    return ()=>clearInterval(timer);
  },[job?.id,job?.status,refresh]);

  const toggle=(idx:number)=>{
    setSelected(existing=>{
      const next=existing.includes(idx)?existing.filter(i=>i!==idx):[...existing,idx];
      return next.length>6?existing:next.sort((a,b)=>a-b);
    });
  };

  async function start(){
    if(!selected.length||busy)return;
    setBusy(true);setError("");
    try{
      const qs=new URLSearchParams({
        model,resolution:String(resolution),indices:selected.join(","),
      });
      const res=await fetch(API+"/captures/"+captureId+"/neural?"+qs.toString(),{
        method:"POST",
      });
      const value=await res.json();
      if(!res.ok)throw Error(value?.detail||"Local neural reconstruction could not start");
      setJob(value as Job);
    }catch(e){setError(e instanceof Error?e.message:"Neural inference failed");}
    finally{setBusy(false);}
  }
  const active=job?.status==="queued"||job?.status==="running";
  return <section className="neural-panel">
    <div className="eyebrow">HYBRID ENGINE / DA3 NEURAL GEOMETRY</div>
    <div className="sfm-head">
      <div>
        <h3>Recover the room with neural multi-view depth</h3>
        <p className="muted">Depth Anything 3 estimates camera poses and depth for multiple photos. We project visible surfaces into 3D, then let you identify the floor and calibrate an editable room.</p>
      </div>
      <span className={"connection "+(cap?.available?"online":"offline")}>
        {cap?.available?"Local DA3 detected":"DA3 not installed"}
      </span>
    </div>
    {recommendation&&<p className="sfm-help">{recommendation}</p>}
    <div className="neural-controls">
      <label className="input-label">Model
        <select value={model} onChange={e=>setModel(e.target.value as "small"|"base")} disabled={active}>
          <option value="small">DA3 Small · recommended for RTX 3050 6 GB</option>
          <option value="base">DA3 Base · comparison experiment</option>
        </select>
      </label>
      <label className="input-label">Input resolution
        <select value={resolution} onChange={e=>setResolution(Number(e.target.value))} disabled={active}>
          <option value={336}>336 px · low VRAM</option>
          <option value={392}>392 px · default</option>
          <option value={448}>448 px · higher detail</option>
        </select>
      </label>
    </div>
    <div className="neural-selection">
      <strong>Choose 1–6 overlapping frames</strong>
      <p className="muted">Start with four photographs of one connected area; this is one aligned neural batch, not the entire room. Avoid mixing disconnected viewpoints.</p>
      <div className="neural-frame-list">{frames.map((frame,i)=><label key={frame.filename} className={"neural-frame "+(selected.includes(i)?"selected":"")}>
        <input type="checkbox" checked={selected.includes(i)} disabled={active}
          onChange={()=>toggle(i)}/>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={API+frame.preview_url} alt={"Room frame "+(i+1)} loading="lazy"/>
        <span>Frame {i+1}</span>
      </label>)}</div>
    </div>
    <div className="neural-start">
      <button className="primary" onClick={()=>void start()}
        disabled={!cap?.available||busy||active||!selected.length||selected.length>6}>
        {busy?"Submitting…":active?"Neural reconstruction in progress":"Generate observed 3D surfaces"}
      </button>
      <span className="muted">{selected.length} selected · CUDA if available · pretrained model downloads on first use</span>
    </div>
    {cap?.available===false&&<p className="sfm-help">
      Install the official Depth Anything 3 package in the backend's Python environment.
      Follow <strong>docs/hybrid-neural-pipeline.md</strong>. The benchmark should be run first.
    </p>}
    {job&&<div className="sfm-job" role="status">
      <div className="sfm-status"><strong>{job.stage}</strong><span>{job.progress}%</span></div>
      <div className="progress-track"><div style={{width:job.progress+"%"}}/></div>
      {job.status==="failed"&&<p className="error-msg">{job.error}</p>}
    </div>}
    {error&&<p className="error-msg" role="alert">{error}</p>}
    {job?.status==="completed"&&job.metrics&&<>
      <div className="sfm-metrics">
        <div><strong>{job.metrics.input_views}</strong><span>Jointly estimated views</span></div>
        <div><strong>{job.metrics.observed_vertices.toLocaleString()}</strong><span>Visible geometry points</span></div>
        <div><strong>{job.metrics.visible_triangles.toLocaleString()}</strong><span>Observed surface triangles</span></div>
      </div>
      <div className="neural-metrics">
        <span>Device: {job.metrics.device}</span>
        <span>Processing: {job.metrics.inference_and_export_seconds}s</span>
        <span>Peak CUDA reserved: {job.metrics.cuda_peak_reserved_mib??"not measured"} MiB</span>
        <a href={API+"/neural/"+job.id+"/point-cloud.ply"} download="observed-cloud.ply">Download neural point cloud</a>
      </div>
      <p className="sfm-help">These surfaces come from learned depth and estimated poses. They are not a verified complete-room mesh. Select a real floor and physically measured reference before generating an editable layout.</p>
      <RoomUnderstandingPanel denseId={job.id} modelKind="neural" onApplyRoom={onApplyRoom}/>
    </>}
  </section>;
}
