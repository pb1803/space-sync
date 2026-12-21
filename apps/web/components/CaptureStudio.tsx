"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import ReconstructionPanel from "./ReconstructionPanel";
import SinglePhotoPanel from "./SinglePhotoPanel";
import OverlapReport from "./OverlapReport";
import NeuralReconstructionPanel from "./NeuralReconstructionPanel";
import type { Layout } from "../lib/room";

const API = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
type Frame = {filename:string;width:number;height:number;sharpness:number;brightness:number;warnings:string[];timestamp_seconds:number|null;preview_url:string};
type Capture = {id:string;source_type:"photos"|"video";status:string;source_files:string[];frame_count:number;frames:Frame[];note:string};
function formatBytes(n:number) {return n<1024*1024 ? (n/1024).toFixed(0)+" KB" : (n/1024/1024).toFixed(1)+" MB";}
export default function CaptureStudio({onOpenMesh,onApplyRoom}:{onOpenMesh?:(denseId:string)=>void;onApplyRoom?:(room:Layout)=>void}){
  const input=useRef<HTMLInputElement>(null);
  const xhrRef=useRef<XMLHttpRequest|null>(null);
  const [files,setFiles]=useState<File[]>([]);
  const [busy,setBusy]=useState(false);
  const [progress,setProgress]=useState(0);
  const [error,setError]=useState("");
  const [history,setHistory]=useState<Capture[]>([]);
  const [active,setActive]=useState<Capture|null>(null);
  const [connection,setConnection]=useState<"checking"|"online"|"offline">("checking");
  const refresh=useCallback(async()=>{
    try{
      const response=await fetch(API+"/captures");
      if(!response.ok)throw Error("API unavailable");
      const data:Capture[]=await response.json();
      setHistory(data);
      setConnection("online");
    }catch{setConnection("offline");}
  },[]);
  useEffect(()=>{void refresh();return ()=>xhrRef.current?.abort();},[refresh]);
  function choose(next:FileList|null) {
    if(!next)return;
    const entries=Array.from(next);
    const video=entries.some(f=>/\.(mp4|mov|webm)$/i.test(f.name));
    const allowed=entries.every(f=>/\.(jpe?g|png|webp|mp4|mov|webm)$/i.test(f.name));
    if(!allowed||entries.length>30||(video&&entries.length!==1)){
      setError("Choose up to 30 photos, or one MP4/MOV/WebM video.");
      return;
    }
    const max=video?150*1024*1024:15*1024*1024;
    if(entries.some(f=>f.size>max)||entries.reduce((s,f)=>s+f.size,0)>160*1024*1024){
      setError("File size limit exceeded: 15 MB per image, 150 MB per video, 160 MB total.");
      return;
    }
    setFiles(entries);setError("");
  }
  function upload(){
    if(!files.length||busy)return;
    const xhr=new XMLHttpRequest();xhrRef.current=xhr;
    const body=new FormData();files.forEach(file=>body.append("files",file));
    xhr.open("POST",API+"/captures");xhr.responseType="json";xhr.timeout=600000;
    setBusy(true);setProgress(0);setError("");
    xhr.upload.onprogress=e=>{if(e.lengthComputable)setProgress(Math.round(e.loaded/e.total*100));};
    xhr.onload=()=>{
      setBusy(false);
      const result=xhr.response;
      if(xhr.status>=200&&xhr.status<300&&result?.id){
        setActive(result as Capture);setFiles([]);if(input.current)input.current.value="";
        void refresh();
      }else{
        const detail=result?.detail;
        setError(typeof detail==="string"?detail:"Upload or preprocessing failed");
      }
    };
    xhr.onerror=()=>{setBusy(false);setError("Cannot reach the local API. Start FastAPI on port 8000.");};
    xhr.ontimeout=()=>{setBusy(false);setError("Processing timed out; try a shorter video.");};
    xhr.onabort=()=>setBusy(false);
    xhr.send(body);
  }
  async function remove(id:string){
    if(!confirm("Delete this capture and all extracted frames?"))return;
    try{
      const response=await fetch(API+"/captures/"+id,{method:"DELETE"});
      if(!response.ok)throw Error("Delete failed");
      if(active?.id===id)setActive(null);
      await refresh();
    }catch{setError("Unable to delete capture");}
  }
  return <section className="capture-shell">
    <div className="capture-top">
      <div><div className="eyebrow">PHASE 3 / ROOM CAPTURE</div><h2>Bring your real space inside.</h2>
      <p className="muted">Upload overlapping photos or a short room walkthrough. Space Sync extracts frames and checks clarity before reconstruction.</p></div>
      <span className={"connection "+connection}>{connection==="online"?"API connected":connection==="offline"?"API offline":"Checking API"}</span>
    </div>
    <div className="capture-grid">
      <div className="capture-card">
        <div className="eyebrow">01 / SELECT SOURCE</div>
        <div className="dropzone" onClick={()=>!busy&&input.current?.click()} role="button" tabIndex={0} onKeyDown={e=>{if(e.key==="Enter"||e.key===" ")input.current?.click();}}>
          <div className="upload-symbol">↑</div><strong>Choose photos or a walkthrough video</strong>
          <p>JPG, PNG, WebP · MP4, MOV, WebM</p><small>Multiple photos or one video · Local processing only</small>
          <input ref={input} type="file" multiple accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/webm" hidden onChange={e=>choose(e.target.files)}/>
        </div>
        {files.length>0&&<div className="selected-files"><strong>{files.length} file{files.length>1?"s":""} selected</strong><div className="file-items">{files.slice(0,8).map((f,i)=><div key={i}><span>{f.name}</span><span className="muted">{formatBytes(f.size)}</span></div>)}{files.length>8&&<p className="muted">+ {files.length-8} more files</p>}</div></div>}
        <div className="upload-actions">
          <button className="primary" disabled={!files.length||busy||connection==="offline"} onClick={upload}>{busy?"Processing…":"Analyze room capture"}</button>
          {busy&&<button onClick={()=>xhrRef.current?.abort()}>Cancel</button>}
          {files.length>0&&!busy&&<button onClick={()=>{setFiles([]);if(input.current)input.current.value="";}}>Clear</button>}
        </div>
        {busy&&<div className="progress-wrap"><div className="progress-track"><div style={{width:progress+"%"}}/></div><p className="muted">Uploaded {progress}% · Frame extraction may continue after transfer.</p></div>}
        {error&&<div className="error-msg" role="alert">{error}</div>}
      </div>
      <div className="capture-card guide-card"><div className="eyebrow">02 / CAPTURE GUIDE</div><h3>Better input, better reconstruction.</h3>
        <ol><li>Walk slowly around the room, keeping walls and corners visible.</li><li>Capture each area from overlapping angles (roughly 60–80% overlap).</li><li>Turn on the lights, avoid strong reflections and motion blur.</li><li>Include floor-to-wall and wall-to-ceiling boundaries.</li><li>For actual 3D, start with 20–30 sequential, overlapping images from different camera positions. A single image can only create a 2.5D AI view.</li></ol>
        <div className="guide-note">Photos are processed on your local FastAPI machine. Optional single-photo AI downloads model weights once, then runs locally.</div>
      </div>
    </div>
    {active&&<div className="capture-results">
      <div className="results-heading"><div><div className="eyebrow">03 / PREPROCESSING RESULT</div><h3>{active.frame_count} frames ready for reconstruction</h3><p className="muted">Source: {active.source_type} · Status: {active.status}. Preprocessed frames are ready. Use Phase 4 below to estimate camera poses and sparse points.</p></div><button onClick={()=>void remove(active.id)}>Delete capture</button></div>
      <div className="frame-grid">{active.frames.map((frame,i)=><div className="frame-card" key={frame.filename}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={API+frame.preview_url} alt={"Extracted room frame "+(i+1)} loading="lazy"/>
        <div className="frame-meta"><strong>Frame {i+1}</strong>{frame.timestamp_seconds!==null&&<span>{frame.timestamp_seconds}s</span>}</div>
        <div className="frame-details">{frame.width}×{frame.height} · Sharpness {Math.round(frame.sharpness)}</div>
        {frame.warnings.map(w=><p className="frame-warning" key={w}>⚠ {w}</p>)}
        {!frame.warnings.length&&<p className="frame-good">Basic sharpness / exposure checks passed · overlap not verified</p>}
      </div>)}</div>
      <OverlapReport captureId={active.id}/>
      <NeuralReconstructionPanel captureId={active.id} frames={active.frames} onApplyRoom={onApplyRoom}/>
      <SinglePhotoPanel captureId={active.id} frames={active.frames}/>
      <ReconstructionPanel captureId={active.id} frameCount={active.frame_count} onOpenMesh={onOpenMesh} onApplyRoom={onApplyRoom}/>
    </div>}
    {history.length>0&&<div className="capture-history"><div className="eyebrow">PREVIOUS CAPTURES</div><div className="history-list">{history.map(c=><button className={active?.id===c.id?"active":""} key={c.id} onClick={()=>setActive(c)}>{c.source_type==="video"?"Video":"Photos"} · {c.frame_count} frames <span className="muted">{c.id.slice(0,8)}</span></button>)}</div></div>}
  </section>;
}
