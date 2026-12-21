"use client";

import { useEffect, useState } from "react";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");
type Overlap={
  status:string;frame_count:number;verified_links?:number;
  feature_counts?:number[];largest_group_size?:number;connected_components?:number;
  isolated:number[];recommendations:string[];note:string;
};
export default function OverlapReport({captureId}:{captureId:string}){
  const [data,setData]=useState<Overlap|null>(null);
  const [loading,setLoading]=useState(false);
  const [error,setError]=useState("");
  useEffect(()=>{
    let active=true;
    setData(null);setError("");setLoading(true);
    void fetch(API+"/captures/"+captureId+"/overlap-report")
      .then(async r=>{
        const value=await r.json();
        if(!r.ok)throw Error(value?.detail||"Could not check photo coverage");
        return value as Overlap;
      }).then(value=>{if(active)setData(value);})
      .catch(e=>{if(active)setError(e instanceof Error?e.message:"Overlap analysis failed");})
      .finally(()=>{if(active)setLoading(false);});
    return ()=>{active=false;};
  },[captureId]);
  return <section className="overlap-panel">
    <div className="eyebrow">CAPTURE COVERAGE / PRE-FLIGHT</div>
    <h3>Do your photos actually connect?</h3>
    <p className="muted">Sharpness alone can't verify a 3D scan. We compare image pairs using OpenCV matches and a geometric consistency test before running COLMAP.</p>
    {loading&&<p className="muted">Checking visual links between uploaded views…</p>}
    {error&&<p className="error-msg">{error}</p>}
    {data&&data.frame_count>1&&<>
      <div className="sfm-metrics">
        <div><strong>{data.largest_group_size??0}/{data.frame_count}</strong><span>Largest connected group</span></div>
        <div><strong>{data.verified_links??0}</strong><span>Verified photo-pair links</span></div>
        <div><strong>{data.connected_components??0}</strong><span>Separate overlap groups</span></div>
      </div>
      {data.isolated.length>0&&<p className="overlap-warning">Frames with no strong visual links: {data.isolated.map(x=>x+1).join(", ")}.</p>}
      {data.recommendations.map((x,i)=><p key={i} className="overlap-warning">⚠ {x}</p>)}
      {!data.recommendations.length&&<p className="overlap-good">The frames form a candidate connected overlap graph. Camera motion and reconstructed geometry still need COLMAP verification.</p>}
    </>}
    {data&&data.frame_count===1&&<p className="sfm-help">One image is suitable for a 2.5D depth-based preview, not complete room geometry. Use the Single-photo AI path below.</p>}
    <p className="muted overlap-disclaimer">These feature links are heuristic. A photo sequence taken from one fixed spot may still fail even if the images appear connected.</p>
  </section>;
}
