"use client";

import { useCallback, useEffect, useState } from "react";
import RoomUnderstandingPanel from "./RoomUnderstandingPanel";
import type { Layout } from "../lib/room";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");
type Quality = "low_vram" | "balanced" | "detailed";
type Metrics = {
  depth_maps:number; raw_fused_points:number; filtered_points:number;
  mesh_vertices:number; mesh_triangles:number; glb_bytes:number;
  quality:Quality; image_max_size:number; note:string;
  mesh_components?:number;
  largest_component_fraction?:number;
  mesh_assessment?:{status:string;warnings:string[];note:string};
};
type DenseJob = {
  id:string; sparse_id:string; capture_id:string; quality:Quality;
  status:"queued"|"running"|"completed"|"failed";
  stage:string; progress:number; error:string|null; metrics:Metrics|null;
};
type Capabilities = {
  colmap_installed:boolean; mesh_dependencies_installed:boolean;
  cuda_required:boolean; presets:Record<string,{max_image_size:number;poisson_depth:number}>;
};

export default function DenseReconstructionPanel({
  sparseJobId, onOpenMesh, onApplyRoom,
}:{sparseJobId:string;onOpenMesh?:(denseId:string)=>void;onApplyRoom?:(room:Layout)=>void}) {
  const [capabilities,setCapabilities]=useState<Capabilities|null>(null);
  const [job,setJob]=useState<DenseJob|null>(null);
  const [quality,setQuality]=useState<Quality>("low_vram");
  const [error,setError]=useState("");
  const [submitting,setSubmitting]=useState(false);

  useEffect(()=>{
    let cancelled=false;
    setJob(null);setError("");setCapabilities(null);
    void Promise.all([
      fetch(API+"/dense/capabilities").then(r=>r.ok?r.json():null).catch(()=>null),
      fetch(API+"/reconstructions/"+sparseJobId+"/dense")
        .then(r=>r.ok?r.json():null).catch(()=>null),
    ]).then(([caps,previous]:[Capabilities|null,DenseJob|null])=>{
      if(cancelled)return;
      setCapabilities(caps);setJob(previous);
      if(previous)setQuality(previous.quality);
    });
    return ()=>{cancelled=true;};
  },[sparseJobId]);

  const refresh=useCallback(async(denseId:string)=>{
    try{
      const r=await fetch(API+"/dense/"+denseId,{cache:"no-store"});
      if(!r.ok)throw Error("Dense job status is unavailable");
      const next:DenseJob=await r.json();
      if(next.sparse_id===sparseJobId)setJob(next);
    }catch{setError("Could not read dense job progress from local FastAPI.");}
  },[sparseJobId]);

  useEffect(()=>{
    if(!job||!["queued","running"].includes(job.status))return;
    const timer=setInterval(()=>void refresh(job.id),2000);
    return ()=>clearInterval(timer);
  },[job?.id,job?.status,refresh]);

  async function start(){
    setSubmitting(true);setError("");
    try{
      const r=await fetch(API+"/reconstructions/"+sparseJobId+"/dense?quality="+quality,{
        method:"POST",
      });
      const data=await r.json();
      if(!r.ok)throw Error(data?.detail||"Dense reconstruction request failed");
      setJob(data as DenseJob);
    }catch(err){setError(err instanceof Error?err.message:"Could not start dense reconstruction");}
    finally{setSubmitting(false);}
  }

  const ready=capabilities?.colmap_installed===true
    && capabilities?.mesh_dependencies_installed===true;
  const active=job?.status==="queued"||job?.status==="running";
  const url=(suffix:string)=>API+"/dense/"+job?.id+"/"+suffix;
  return <section className="dense-panel">
    <div className="sfm-head">
      <div><div className="eyebrow">PHASE 5 / DENSE RECONSTRUCTION</div>
        <h3>Turn sparse features into a 3D room mesh</h3>
        <p className="muted">GPU multi-view depth maps → fused colored point cloud → Open3D Poisson mesh → GLB.</p>
      </div>
      <span className={"connection "+(ready?"online":"offline")}>{ready?"Dense tools ready":"Dense tools missing"}</span>
    </div>
    <div className="dense-actions">
      <label className="input-label">
        Reconstruction quality
        <select value={quality} onChange={e=>setQuality(e.target.value as Quality)}
          disabled={active||submitting}>
          <option value="low_vram">RTX 3050 · Low VRAM (768px)</option>
          <option value="balanced">Balanced (1024px)</option>
          <option value="detailed">Detailed (1400px)</option>
        </select>
      </label>
      <button className="primary" disabled={!ready||active||submitting} onClick={()=>void start()}>
        {submitting?"Starting…":active?"Dense reconstruction running":job?.status==="failed"?"Retry dense reconstruction":job?.status==="completed"?"Reconstruct using selected quality":"Generate 3D mesh"}
      </button>
    </div>
    {!ready&&<p className="sfm-help">
      Install a CUDA-enabled COLMAP executable, then install Open3D + trimesh with
      <code> pip install -r requirements-dense.txt</code> in the API environment.
      These run locally; the site does not use paid AI APIs.
    </p>}
    {job&&<div className="sfm-job" role="status">
      <div className="sfm-status"><strong>{job.stage}</strong><span>{job.progress}%</span></div>
      <div className="progress-track"><div style={{width:job.progress+"%"}}/></div>
      {job.status==="failed"&&<div className="error-msg">{job.error||"Dense reconstruction failed."}</div>}
      {active&&<p className="sfm-help">Large GPU stages may take time. Keep the local API process running.</p>}
    </div>}
    {error&&<div className="error-msg" role="alert">{error}</div>}
    {job?.status==="completed"&&job.metrics&&<>
      <div className="sfm-metrics">
        <div><strong>{job.metrics.depth_maps}</strong><span>Reconstructed depth maps</span></div>
        <div><strong>{job.metrics.raw_fused_points.toLocaleString()}</strong><span>Fused 3D points</span></div>
        <div><strong>{job.metrics.mesh_triangles.toLocaleString()}</strong><span>Mesh triangles</span></div>
      </div>
      {job.metrics.mesh_assessment?.status==="review_needed"&&
        <div className="error-msg" role="alert">
          <strong>Generated mesh may be incomplete.</strong>
          {job.metrics.mesh_assessment.warnings.map((warning,i)=><p key={i}>{warning}</p>)}
          <p>Processing completed, but these structural checks do not certify that the model accurately represents your room.</p>
        </div>}
            <div className="dense-exports">
        <a href={url("point-cloud.ply")} download="fused.ply">Download dense cloud PLY</a>
        <a href={url("mesh.ply")} download="clean-mesh.ply">Download mesh PLY</a>
        <a href={url("mesh.glb")} download="reconstructed-room.glb">Download GLB</a>
        {onOpenMesh&&<button className="primary" onClick={()=>onOpenMesh(job.id)}>
          Open in 3D Studio
        </button>}
      </div>
      <RoomUnderstandingPanel denseId={job.id} onApplyRoom={onApplyRoom}/>
    </>}
    <p className="sfm-help">The generated mesh has arbitrary reconstruction scale. Accurate room dimensions, object recognition and editing reconstructed walls are planned for Phase 6.</p>
  </section>;
}
