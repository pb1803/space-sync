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
  const [showAdvanced,setShowAdvanced]=useState(false);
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
  return <section className="capture-shell capture-simplified">
    <div className="capture-top">
      <div><div className="eyebrow">SPACE SYNC / ROOM SCAN</div>
        <h2>Turn room photos into 3D.</h2>
        <p className="muted">Upload 10–12 overlapping photos from different positions. Generate the room, then arrange your furniture.</p>
      </div>
      <span className={"connection "+connection}>
        {connection==="online"?"Local processing ready":connection==="offline"?"Start local API":"Connecting…"}
      </span>
    </div>

    <div className="capture-card simple-upload">
      <div className="eyebrow">01 / ADD PHOTOS</div>
      <div className="dropzone" onClick={()=>!busy&&input.current?.click()}
        role="button" tabIndex={0}
        onKeyDown={e=>{if(e.key==="Enter"||e.key===" ")input.current?.click();}}>
        <div className="upload-symbol">↑</div>
        <strong>Select room photos</strong>
        <p>10–12 overlapping JPG, PNG or WebP photos recommended</p>
        <small>Or one slow walkthrough video · Processed locally</small>
        <input ref={input} type="file" hidden multiple
          accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/webm"
          onChange={e=>choose(e.target.files)}/>
      </div>
      {files.length>0&&<p className="muted">
        {files.length} file{files.length===1?"":"s"} selected · {formatBytes(files.reduce((n,f)=>n+f.size,0))}
      </p>}
      <div className="upload-actions">
        <button className="primary" disabled={!files.length||busy||connection==="offline"} onClick={upload}>
          {busy?"Preparing photos…":"Continue"}
        </button>
        {busy&&<button onClick={()=>xhrRef.current?.abort()}>Cancel</button>}
        {files.length>0&&!busy&&<button onClick={()=>{
          setFiles([]);if(input.current)input.current.value="";
        }}>Clear</button>}
      </div>
      {busy&&<div className="progress-wrap"><div className="progress-track">
        <div style={{width:progress+"%"}}/></div>
        <p className="muted">{progress}% uploaded</p></div>}
      {error&&<div role="alert" className="error-msg">{error}</div>}
    </div>

    {active&&<section className="capture-results">
      <div className="results-heading">
        <div><div className="eyebrow">PHOTOS READY</div>
          <h3>{active.frame_count} room views uploaded</h3></div>
        <button onClick={()=>void remove(active.id)}>Delete</button>
      </div>
      <div className="simple-frame-strip">{active.frames.slice(0,12).map((f,i)=>
        /* eslint-disable-next-line @next/next/no-img-element */
        <img key={f.filename} src={API+f.preview_url} alt={"Room photo "+(i+1)} loading="lazy"/>)}
      </div>
      <NeuralReconstructionPanel captureId={active.id} frames={active.frames}
        onApplyRoom={onApplyRoom}/>
      <button className="advanced-toggle" onClick={()=>setShowAdvanced(v=>!v)}
        aria-expanded={showAdvanced}>
        {showAdvanced?"Hide advanced reconstruction tools":"Advanced diagnostics (optional)"}
      </button>
      {showAdvanced&&<div className="advanced-capture">
        <OverlapReport captureId={active.id}/>
        <SinglePhotoPanel captureId={active.id} frames={active.frames}/>
        <ReconstructionPanel captureId={active.id} frameCount={active.frame_count}
          onOpenMesh={onOpenMesh} onApplyRoom={onApplyRoom}/>
      </div>}
    </section>}

    {history.length>0&&<div className="capture-history compact-history">
      <div className="eyebrow">PREVIOUS UPLOADS</div>
      <div className="history-list">{history.map(c=>
        <button key={c.id} className={active?.id===c.id?"active":""}
          onClick={()=>setActive(c)}>
          {c.source_type==="video"?"Video":"Photos"} · {c.frame_count} views
        </button>)}</div>
    </div>}
  </section>;
}
