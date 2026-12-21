"use client";

import { useCallback, useEffect, useState } from "react";
import ReconstructedRoomView, { type Point3, type RoomPlane } from "./ReconstructedRoomView";
import { isLayout, type Layout } from "../lib/room";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");

type AnalysisJob = {
  id:string;status:"queued"|"running"|"completed"|"failed";
  stage:string;progress:number;error:string|null;plane_count:number|null;
};
type PlaneResult = {
  planes:RoomPlane[];total_source_points:number;note:string;
};
type Surface = {
  id:number;label:string;orientation_agreement:number;height_from_floor_m:number;
};
type LayoutProposal = {
  status:"awaiting_user_confirmation";
  proposal:Layout;
  calibration:{
    floor_plane_id:number;measured_distance_m:number;
    measured_baseline_colmap_units:number;meters_per_colmap_unit:number;flip_up:boolean;
  };
  surface_labels:Surface[];
  warnings:string[];
  note:string;
};

export default function RoomUnderstandingPanel({
  denseId,onApplyRoom,modelKind="dense",
}:{
  denseId:string;onApplyRoom?:(room:Layout)=>void;modelKind?:"dense"|"neural";
}){
  const [job,setJob]=useState<AnalysisJob|null>(null);
  const pathBase=API+"/"+modelKind+"/"+denseId;
  const [planes,setPlanes]=useState<RoomPlane[]>([]);
  const [floorId,setFloorId]=useState<number|null>(null);
  const [points,setPoints]=useState<Point3[]>([]);
  const [knownMeters,setKnownMeters]=useState(1);
  const [flipUp,setFlipUp]=useState(false);
  const [proposal,setProposal]=useState<LayoutProposal|null>(null);
  const [edited,setEdited]=useState<Layout|null>(null);
  const [pending,setPending]=useState(false);
  const [error,setError]=useState("");
  const [applied,setApplied]=useState(false);

  const loadPlanes=useCallback(async()=>{
    try{
      const r=await fetch(pathBase+"/planes",{cache:"no-store"});
      if(!r.ok)throw Error("Plane candidates are unavailable");
      const result:PlaneResult=await r.json();
      setPlanes(result.planes);
    }catch(e){setError(e instanceof Error?e.message:"Could not read candidate planes");}
  },[pathBase]);

  useEffect(()=>{
    let cancelled=false;
    setJob(null);setPlanes([]);setFloorId(null);setPoints([]);setProposal(null);
    setEdited(null);setError("");setApplied(false);
    void fetch(pathBase+"/analysis",{cache:"no-store"})
      .then(r=>r.ok?r.json():null).then((previous:AnalysisJob|null)=>{
        if(!cancelled&&previous){setJob(previous);if(previous.status==="completed")void loadPlanes();}
      }).catch(()=>{});
    return ()=>{cancelled=true;};
  },[denseId,pathBase,loadPlanes]);

  useEffect(()=>{
    if(!job||!["queued","running"].includes(job.status))return;
    const timer=setInterval(()=>{
      void fetch(pathBase+"/analysis",{cache:"no-store"})
        .then(r=>{if(!r.ok)throw Error("Analysis status unavailable");return r.json();})
        .then((next:AnalysisJob)=>setJob(next))
        .catch(()=>setError("Cannot read room-analysis job status."));
    },2000);
    return ()=>clearInterval(timer);
  },[denseId,pathBase,job?.status,job?.id]);

  useEffect(()=>{
    if(job?.status==="completed"&&planes.length===0)void loadPlanes();
  },[job?.status,planes.length,loadPlanes]);

  async function startAnalysis(force=false){
    setPending(true);setError("");setProposal(null);setEdited(null);setApplied(false);
    try{
      const r=await fetch(pathBase+"/analyze"+(modelKind==="dense"?"?force="+force:""),{method:"POST"});
      const data=await r.json();
      if(!r.ok)throw Error(data?.detail||"Plane analysis could not be started");
      setJob(modelKind==="neural"?{
        id:data.id,status:data.analysis_status,stage:data.analysis_stage,
        progress:data.analysis_progress,error:data.analysis_error,plane_count:data.plane_count,
      }:data as AnalysisJob);
      if(force){setPlanes([]);setFloorId(null);setPoints([]);}
      if((modelKind==="neural"?data.analysis_status:data.status)==="completed")void loadPlanes();
    }catch(e){setError(e instanceof Error?e.message:"Could not start plane analysis");}
    finally{setPending(false);}
  }

  function pick(point:Point3){
    setPoints(prev=>prev.length>=2?[point]:[...prev,point]);
    setProposal(null);setEdited(null);setApplied(false);
  }

  async function calibrate(){
    if(floorId===null||points.length!==2)return;
    setPending(true);setError("");setProposal(null);setEdited(null);setApplied(false);
    try{
      const r=await fetch(pathBase+"/layout-proposal",{
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({
          floor_plane_id:floorId,
          point_a:points[0],point_b:points[1],
          known_distance_m:knownMeters,
          flip_up:flipUp,
        }),
      });
      const data=await r.json();
      if(!r.ok)throw Error(data?.detail||"Could not estimate room dimensions");
      const proposal=data as LayoutProposal;
      if(!isLayout(proposal.proposal))throw Error("Server returned an invalid editable room");
      setProposal(proposal);setEdited(proposal.proposal);
    }catch(e){setError(e instanceof Error?e.message:"Could not calibrate reconstructed room");}
    finally{setPending(false);}
  }

  function adjust(key:"width"|"length"|"height",raw:string){
    const value=Number(raw);
    if(!Number.isFinite(value)||value<1||value>20)return;
    setEdited(current=>current?{...current,[key]:value}:current);
  }

  function apply(){
    if(!edited||!isLayout(edited)||!onApplyRoom)return;
    setApplied(true);
    onApplyRoom({...edited,items:[]});
  }

  const active=job?.status==="queued"||job?.status==="running";
  const chosen=planes.find(p=>p.id===floorId)||null;
  const metricDistance=points.length===2
    ?Math.hypot(...points[0].map((x,i)=>x-points[1][i]))
    :null;

  return <section className="understanding-panel">
    <div className="sfm-head">
      <div><div className="eyebrow">PHASE 6 / ROOM UNDERSTANDING</div>
        <h3>Identify surfaces and create an editable room</h3>
        <p className="muted">Identify candidate planes, confirm the floor and measure one reference distance. Your new layout is reviewed before being applied.</p>
      </div>
      <span className={"connection "+(job?.status==="completed"?"online":"")}>
        {job?.status==="completed"?planes.length+" planes found":job?.status??"Not analyzed"}
      </span>
    </div>

    <div className="understanding-actions">
      <button className="primary" disabled={active||pending} onClick={()=>void startAnalysis(job?.status==="completed")}>
        {active?"Analyzing room surfaces…":job?.status==="completed"?"Reanalyze surfaces":"Analyze surfaces"}
      </button>
      {job&&<span className="muted">{job.stage} · {job.progress}%</span>}
    </div>
    {job?.status==="failed"&&<p role="alert" className="error-msg">{job.error||"Plane analysis failed; try a higher-quality room scan."}</p>}
    {error&&<p role="alert" className="error-msg">{error}</p>}
    {active&&<div className="progress-track"><div style={{width:job?.progress+"%"}}/></div>}

    {planes.length===0&&<ReconstructedRoomView denseId={denseId} modelKind={modelKind} compact/>}

    {planes.length>0&&<>
      <div className="understanding-step"><div className="eyebrow">01 / CONFIRM THE FLOOR</div>
        <h4>Select the plane that represents your floor</h4>
        <p className="muted">The largest plane may be a wall or table. Select based on your room photos; no automatic label is treated as authoritative.</p>
        <div className="plane-choices">
          {planes.map(plane=><button key={plane.id} className={floorId===plane.id?"plane-choice picked":"plane-choice"} onClick={()=>{
            setFloorId(plane.id);setProposal(null);setEdited(null);setApplied(false);
          }}>
            <span><strong>Plane {plane.id+1}</strong><small>{plane.support_points.toLocaleString()} supporting points</small></span>
            <span className="muted">{plane.area_units2.toFixed(2)} scene units²</span>
          </button>)}
        </div>
        {floorId===null&&<div className="sfm-help">Choose a floor candidate before calibrating.</div>}
      </div>
      <div className="understanding-step"><div className="eyebrow">02 / MEASURE ONE REFERENCE</div>
        <h4>Pick two positions whose distance you know</h4>
        <p className="muted">Click two points on the model. Use a real tape-measured straight-line distance, e.g. one wall edge or a known piece of furniture.</p>
        <ReconstructedRoomView
          denseId={denseId} modelKind={modelKind} compact onPickPoint={pick}
          pickedPoints={points} selectedPlane={chosen}
        />
        <div className="reference-info">
          <span>Reference points selected: <strong>{points.length}/2</strong></span>
          <span>Reconstruction distance: <strong>{metricDistance===null?"—":metricDistance.toFixed(4)+" scene units"}</strong></span>
          <button disabled={!points.length} onClick={()=>{setPoints([]);setProposal(null);setEdited(null);}}>Clear points</button>
        </div>
        <label className="input-label understanding-measure">
          Measured physical distance (meters)
          <input type="number" min=".1" max="30" step=".01" value={knownMeters}
            onChange={e=>{setKnownMeters(Number(e.target.value));setProposal(null);setEdited(null);}}/>
        </label>
        <label className="sfm-gpu">
          <input type="checkbox" checked={flipUp} onChange={e=>{setFlipUp(e.target.checked);setProposal(null);setEdited(null);}}/>
          Reverse floor-to-ceiling direction (if the reconstruction is upside down)
        </label>
        <button className="primary" disabled={pending||floorId===null||points.length!==2||!Number.isFinite(knownMeters)||knownMeters<.1||knownMeters>30}
          onClick={()=>void calibrate()}>
          {pending?"Calculating…":"Estimate editable room dimensions"}
        </button>
      </div>
    </>}

    {proposal&&edited&&<div className="understanding-step understanding-review">
      <div className="eyebrow">03 / REVIEW BEFORE APPLYING</div>
      <h4>Proposed rectangular room</h4>
      <p className="muted">Scale: {proposal.calibration.meters_per_colmap_unit.toFixed(5)} meters per scene unit. Dimensions are estimates, not automatically verified measurements.</p>
      <div className="understanding-dimensions">{(["width","length","height"] as const).map(key=>
        <label key={key} className="input-label">
          {key[0].toUpperCase()+key.slice(1)} (m)
          <input type="number" min="1" max="20" step=".01" value={edited[key]}
            onChange={e=>adjust(key,e.target.value)}/>
        </label>)}
      </div>
      <div className="understanding-labels">{proposal.surface_labels.map(plane=>
        <span key={plane.id}>Plane {plane.id+1}: {plane.label.replace("_"," ")}</span>)}
      </div>
      <div className="understanding-warnings">{proposal.warnings.map(w=><p key={w}>• {w}</p>)}</div>
      <button className="primary" disabled={!onApplyRoom||applied} onClick={apply}>
        {applied?"Layout applied":"Confirm and open editable room"}
      </button>
      {!onApplyRoom&&<p className="muted">Open the project workspace to apply the room layout.</p>}
    </div>}
  </section>;
}
