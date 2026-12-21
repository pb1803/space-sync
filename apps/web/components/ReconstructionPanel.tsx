"use client";
import { useCallback, useEffect, useState } from "react";
import SparseCloudViewer, { type SparseCloud } from "./SparseCloudViewer";
import DenseReconstructionPanel from "./DenseReconstructionPanel";
import type { Layout } from "../lib/room";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");
type Job = {
  id:string;capture_id:string;status:"queued"|"running"|"completed"|"failed";
  stage:string;progress:number;error:string|null;use_gpu:boolean;
  metrics:null|{registered_images:number;input_images:number;sparse_points:number;mean_reprojection_error_pixels:number|null};
};
type Capabilities={colmap_installed:boolean;colmap_executable:string|null;phase:string};
type Result={
  registration_fraction:number;
  matched_pairs_diagnostic:Array<{from:string;to:string;orb_ratio_matches:number}>;
  colmap_matching:{verified_image_pairs:number|null;verified_correspondences:number|null;sift_keypoints:number|null};
  note:string;
  quality?:{status:string;warnings:string[];note:string};
};

export default function ReconstructionPanel({captureId,frameCount,onOpenMesh,onApplyRoom}:{captureId:string;frameCount:number;onOpenMesh?:(denseId:string)=>void;onApplyRoom?:(room:Layout)=>void}){
  const [capabilities,setCapabilities]=useState<Capabilities|null>(null);
  const [job,setJob]=useState<Job|null>(null);
  const [cloud,setCloud]=useState<SparseCloud|null>(null);
  const [result,setResult]=useState<Result|null>(null);
  const [useGPU,setUseGPU]=useState(true);
  const [error,setError]=useState("");
  const [starting,setStarting]=useState(false);
  const [acknowledgeWeakScan,setAcknowledgeWeakScan]=useState(false);

  useEffect(()=>{
    let canceled=false;
    setJob(null);setCloud(null);setResult(null);setError("");setAcknowledgeWeakScan(false);
    void Promise.all([
      fetch(API+"/sfm/capabilities").then(r=>r.ok?r.json():null).catch(()=>null),
      fetch(API+"/captures/"+captureId+"/reconstruction").then(r=>r.ok?r.json():null).catch(()=>null),
    ]).then(([caps,previous])=>{if(!canceled){setCapabilities(caps);setJob(previous);}});
    return ()=>{canceled=true;};
  },[captureId]);

  const refresh=useCallback(async(id:string)=>{
    try{
      const response=await fetch(API+"/reconstructions/"+id,{cache:"no-store"});
      if(!response.ok)throw Error("Reconstruction status unavailable");
      const data:Job=await response.json();
      if(data.capture_id===captureId)setJob(data);
    }catch{setError("Cannot contact reconstruction worker. Check the local API.");}
  },[captureId]);
  useEffect(()=>{
    if(!job || !["queued","running"].includes(job.status))return;
    const timer=setInterval(()=>void refresh(job.id),1800);
    return ()=>clearInterval(timer);
  },[job,refresh]);

  useEffect(()=>{
    if(!job || job.status!=="completed")return;
    let canceled=false;
    void Promise.all([
      fetch(API+"/reconstructions/"+job.id+"/cloud").then(async r=>{if(!r.ok)throw Error("Point cloud could not be loaded");return r.json() as Promise<SparseCloud>;}),
      fetch(API+"/reconstructions/"+job.id+"/result").then(async r=>{if(!r.ok)throw Error("Metrics could not be loaded");return r.json() as Promise<Result>;}),
    ]).then(([points,metrics])=>{if(!canceled){setCloud(points);setResult(metrics);}})
      .catch(e=>{if(!canceled)setError(e instanceof Error?e.message:"Failed to load point cloud");});
    return ()=>{canceled=true;};
  },[job?.id,job?.status]);

  async function start(){
    setStarting(true);setError("");setCloud(null);setResult(null);setAcknowledgeWeakScan(false);
    try{
      const response=await fetch(API+"/captures/"+captureId+"/reconstruct?use_gpu="+useGPU,{method:"POST"});
      const data=await response.json();
      if(!response.ok)throw Error(data?.detail||"Unable to start reconstruction");
      setJob(data as Job);
    }catch(e){setError(e instanceof Error?e.message:"Unable to start reconstruction");}
    finally{setStarting(false);}
  }

  const registered=job?.metrics?.registered_images??0;
  const total=job?.metrics?.input_images??0;
  const points=job?.metrics?.sparse_points??0;
  const weakScan=job?.status==="completed"&&(registered<8||(total>0&&registered/total<.7)||points<3000);
  const qualityWarnings=result?.quality?.warnings??[
    ...(registered<8?[registered+" registered views: capture more overlapping photos from different positions."]:[]),
    ...(total>0&&registered/total<.7?["Low camera registration rate: "+registered+" of "+total+" views."]:[]),
    ...(points<3000?["Only "+points.toLocaleString()+" sparse points. The visible room may be highly incomplete."]:[]),
  ];
  const active=job?.status==="queued"||job?.status==="running";
  const installed=capabilities?.colmap_installed===true;
  return <div className="sfm-panel">
    <div className="sfm-head"><div><div className="eyebrow">PHASE 4 / STRUCTURE FROM MOTION</div>
      <h3>Reconstruct camera poses & sparse geometry</h3>
      <p className="muted">COLMAP extracts SIFT features, matches overlapping views and triangulates sparse 3D points.</p></div>
      <span className={"connection "+(installed?"online":"offline")}>{installed?"COLMAP detected":"COLMAP not detected"}</span>
    </div>
    <div className="sfm-actions">
      <label className="sfm-gpu"><input type="checkbox" checked={useGPU} onChange={e=>setUseGPU(e.target.checked)}/> Use GPU acceleration (RTX 3050)</label>
      <button className="primary" disabled={starting||active||!installed||frameCount<3} onClick={()=>void start()}>
        {starting?"Submitting…":active?"Reconstruction in progress":job?.status==="completed"?"Reconstruct again":"Start sparse reconstruction"}
      </button>
    </div>
    {!installed&&<p className="sfm-help">The local COLMAP CLI is required. Install COLMAP and add it to PATH or configure SPACE_SYNC_COLMAP_BIN before starting the API.</p>}
    {frameCount<3&&<p className="sfm-help">At least three frames are required; eight or more sharp overlapping views are recommended.</p>}
    {job&&<div className="sfm-job" role="status"><div className="sfm-status">
      <strong>{job.status==="failed"?"Reconstruction failed":job.status==="completed"?"Sparse reconstruction completed":job.stage}</strong>
      <span>{job.progress}%</span></div>
      <div className="progress-track"><div style={{width:job.progress+"%"}}/></div>
      {job.status==="failed"&&<p className="error-msg">{job.error||"COLMAP could not reconstruct this capture."}</p>}
    </div>}
    {error&&<div className="error-msg" role="alert">{error}</div>}
    {job?.status==="completed"&&job.metrics&&<div className="sfm-metrics">
      <div><strong>{job.metrics.registered_images}/{job.metrics.input_images}</strong><span>Camera views registered</span></div>
      <div><strong>{job.metrics.sparse_points.toLocaleString()}</strong><span>Triangulated points</span></div>
      <div><strong>{job.metrics.mean_reprojection_error_pixels?.toFixed(2)??"—"}</strong><span>Mean reprojection error (px)</span></div>
    </div>}
    {result?.colmap_matching?.verified_image_pairs!=null&&<p className="sfm-help">SIFT features: {result.colmap_matching.sift_keypoints?.toLocaleString() ?? "—"} · Geometrically verified pairs: {result.colmap_matching.verified_image_pairs.toLocaleString()} · Verified correspondences: {result.colmap_matching.verified_correspondences?.toLocaleString() ?? "—"}</p>}
    {cloud&&<><SparseCloudViewer cloud={cloud}/>
      <div className="sfm-download"><span className="muted">Sparse cloud: {cloud.points.length.toLocaleString()} displayed out of {cloud.total_points.toLocaleString()} reconstructed points.</span>
        <div className="sfm-download-links"><a href={API+"/reconstructions/"+job?.id+"/ply"} download="space-sync-sparse.ply">Download sparse PLY</a>
          <a href={API+"/reconstructions/"+job?.id+"/export"} download="space-sync-sparse-colmap.zip">Export COLMAP model ZIP</a></div>
      </div>
      {result&&<p className="sfm-help">{result.note} Adjacent-frame ORB matches are diagnostic only; COLMAP uses SIFT matching for reconstruction.</p>}
    </>}
    {weakScan&&<div className="error-msg" role="alert">
      <strong>Reconstruction quality needs attention.</strong>
      <p>This sparse result is too incomplete to trust as a whole-room model. A dense mesh may contain small fragments even if processing succeeds.</p>
      <ul>{qualityWarnings.map((warning,i)=><li key={i}>{warning}</li>)}</ul>
      <label className="sfm-gpu">
        <input type="checkbox" checked={acknowledgeWeakScan} onChange={e=>setAcknowledgeWeakScan(e.target.checked)}/>
        I understand this is an incomplete scan and still want an experimental dense mesh.
      </label>
    </div>}
    {job?.status==="completed"&&(!weakScan||acknowledgeWeakScan)&&
      <DenseReconstructionPanel sparseJobId={job.id} onOpenMesh={onOpenMesh} onApplyRoom={onApplyRoom}/>}
    {weakScan&&!acknowledgeWeakScan&&<p className="sfm-help">Dense processing is paused for this low-coverage scan. Keep this capture as diagnostic evidence, then upload a better connected photo sequence. You can override this warning for experiments.</p>}
  </div>;
}
