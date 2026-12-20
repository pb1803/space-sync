"use client";
import { Canvas, ThreeEvent } from "@react-three/fiber";
import { Grid, OrbitControls, TransformControls, Environment } from "@react-three/drei";
import { Suspense, useEffect, useRef, useState } from "react";
import type { Group } from "three";

type Kind = "sofa" | "table" | "bed" | "chair" | "cabinet";
type Item = { id: string; kind: Kind; position: [number,number,number]; rotation: number };
type Layout = { name: string; width: number; length: number; height: number; items: Item[] };
const INITIAL: Layout = { name:"My first room", width:5, length:6, height:3, items:[] };
const SIZE: Record<Kind,[number,number,number]> = {sofa:[2.1,.8,.85],table:[1.3,.75,1],bed:[1.9,.5,2.1],chair:[.65,.9,.65],cabinet:[1.2,1.7,.5]};
const COLOR: Record<Kind,string> = {sofa:"#b99183",table:"#b6a083",bed:"#b3a7cc",chair:"#88a7c4",cabinet:"#c8b394"};
const KINDS: Kind[] = ["sofa","table","bed","chair","cabinet"];
function clamp(n:number,min:number,max:number){return Math.min(max,Math.max(min,n));}
function valid(v:unknown):v is Layout { if(!v || typeof v!=="object")return false;const x=v as Layout;return typeof x.name==="string" && [x.width,x.length,x.height].every(n=>typeof n==="number"&&Number.isFinite(n)&&n>=1&&n<=20)&&Array.isArray(x.items)&&x.items.every(i=>typeof i.id==="string"&&KINDS.includes(i.kind)&&Array.isArray(i.position)&&i.position.length===3&&i.position.every(n=>typeof n==="number"&&Number.isFinite(n))&&typeof i.rotation==="number"&&Number.isFinite(i.rotation)); }
function Furniture({item,selected,onSelect,onCommit,mode,room}:{item:Item;selected:boolean;onSelect:()=>void;onCommit:(pos:[number,number,number],rotation:number)=>void;mode:"translate"|"rotate";room:Layout}){
 const ref=useRef<Group>(null);
 const dims=SIZE[item.kind];
 const object=<group ref={ref} position={item.position} rotation={[0,item.rotation,0]} onPointerDown={(e:ThreeEvent<PointerEvent>)=>{e.stopPropagation();onSelect();}}>
 <mesh castShadow receiveShadow position={[0,dims[1]/2,0]}><boxGeometry args={dims}/><meshStandardMaterial color={COLOR[item.kind]} roughness={.75}/></mesh>
 {item.kind==="sofa"&&<mesh castShadow position={[0,.7,-dims[2]/2+.08]}><boxGeometry args={[dims[0],.65,.16]}/><meshStandardMaterial color="#a17a6c"/></mesh>}
 {item.kind==="bed"&&<mesh castShadow position={[0,.55,-.65]}><boxGeometry args={[1.4,.15,.45]}/><meshStandardMaterial color="#f8f7f4"/></mesh>}
 </group>;
 const commit=()=>{const g=ref.current;if(!g)return;const x=clamp(g.position.x,-room.width/2+dims[0]/2,room.width/2-dims[0]/2);const z=clamp(g.position.z,-room.length/2+dims[2]/2,room.length/2-dims[2]/2);onCommit([Math.round(x*10)/10,0,Math.round(z*10)/10],Math.round(g.rotation.y*100)/100);};
 return selected?<TransformControls mode={mode} showY={false} onMouseUp={commit}>{object}</TransformControls>:object;
}
export default function Home(){
 const [layout,setLayout]=useState<Layout>(INITIAL),[selected,setSelected]=useState<string|null>(null),[mode,setMode]=useState<"translate"|"rotate">("translate"),[ready,setReady]=useState(false),[notice,setNotice]=useState("");
 const fileRef=useRef<HTMLInputElement>(null);
 useEffect(()=>{try{const raw=localStorage.getItem("space-sync-layout-v1");if(raw){const data:unknown=JSON.parse(raw);if(valid(data))setLayout(data);}}catch{}setReady(true);},[]);
 useEffect(()=>{if(ready)localStorage.setItem("space-sync-layout-v1",JSON.stringify(layout));},[layout,ready]);
 const update=(patch:Partial<Layout>)=>setLayout(v=>({...v,...patch}));
 const add=(kind:Kind)=>{const id=crypto.randomUUID();setLayout(v=>({...v,items:[...v.items,{id,kind,position:[0,0,0],rotation:0}]}));setSelected(id);setMode("translate");};
 const remove=()=>{setLayout(v=>({...v,items:v.items.filter(i=>i.id!==selected)}));setSelected(null);};
 const exportJSON=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(layout,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download="space-sync-layout.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
 const importJSON=async(file?:File)=>{if(!file)return;try{if(file.size>1_000_000)throw Error("File too large");const data:unknown=JSON.parse(await file.text());if(!valid(data))throw Error("Invalid room layout");setLayout(data);setSelected(null);setNotice("Layout imported successfully");}catch(e){setNotice(e instanceof Error?e.message:"Unable to import");}};
 const dimension=(key:"width"|"length"|"height",value:string)=>{const n=Number(value);if(Number.isFinite(n)&&n>=1&&n<=20)update({[key]:n});};
 return <div className="shell">
 <aside className="side"><div className="brand"><span className="brand-mark">S</span> Space Sync<span className="brand-dot">.</span></div><p className="muted">Make room for possibility.</p><div className="side-section"><div className="eyebrow">YOUR WORKSPACE</div><label className="input-label">Room name<input value={layout.name} maxLength={100} onChange={e=>update({name:e.target.value})}/></label><div className="eyebrow" style={{marginTop:25}}>DIMENSIONS · METERS</div>{(["width","length","height"] as const).map(k=><label className="field" key={k}><span>{k[0].toUpperCase()+k.slice(1)}</span><input aria-label={k} type="number" min="1" max="20" step=".1" value={layout[k]} onChange={e=>dimension(k,e.target.value)}/></label>)}</div><div className="side-section"><div className="eyebrow">FURNITURE LIBRARY</div><p className="muted small">Select an object to move or rotate it.</p><div className="furniture-list">{KINDS.map(kind=><button className="furniture-button" key={kind} onClick={()=>add(kind)}><span className="furniture-icon">{({sofa:"▰",table:"▤",bed:"▣",chair:"▥",cabinet:"▦"} as Record<Kind,string>)[kind]}</span><span>{kind[0].toUpperCase()+kind.slice(1)}</span><span className="plus">+</span></button>)}</div></div><div className="side-bottom"><div className="hint">Layouts automatically save in this browser. Export a copy to keep them safe.</div></div></aside>
 <main className="main"><header className="header"><div><div className="eyebrow">SPACE SYNC / 3D STUDIO</div><h1>Design your space<span className="brand-dot">.</span></h1><p className="muted">A fresh perspective on the room you call yours.</p></div><div className="header-actions"><button onClick={()=>fileRef.current?.click()}>Import JSON</button><input ref={fileRef} type="file" accept=".json,application/json" hidden onChange={e=>{void importJSON(e.target.files?.[0]);e.target.value="";}}/><button className="primary" onClick={exportJSON}>Export layout</button></div></header>
 <section className="editor"><div className="editor-toolbar"><div className="toolgroup"><span className="status-dot"/> <span>3D EDITOR</span><span className="separator"/><button className={mode==="translate"?"active":""} onClick={()=>setMode("translate")}>Move</button><button className={mode==="rotate"?"active":""} onClick={()=>setMode("rotate")}>Rotate</button></div><div className="toolgroup"><span>{layout.items.length} objects</span><button disabled={!selected} onClick={remove}>Delete selected</button><button onClick={()=>setSelected(null)}>Deselect</button></div></div>
 <div className="viewport"><Canvas shadows camera={{position:[8,7,9],fov:48}} onPointerMissed={()=>setSelected(null)}><color attach="background" args={["#edf2f8"]}/><ambientLight intensity={1.7}/><directionalLight castShadow position={[4,9,5]} intensity={2.2} shadow-mapSize={[1024,1024]}/><Suspense fallback={null}><Grid infiniteGrid sectionColor="#c4cedd" cellColor="#d9e1eb" fadeDistance={35}/><mesh receiveShadow position={[0,-.075,0]}><boxGeometry args={[layout.width,.15,layout.length]}/><meshStandardMaterial color="#e7ded3"/></mesh><mesh position={[-layout.width/2,layout.height/2,0]}><boxGeometry args={[.1,layout.height,layout.length]}/><meshStandardMaterial color="#f7f5f0" transparent opacity={.65}/></mesh><mesh position={[0,layout.height/2,-layout.length/2]}><boxGeometry args={[layout.width,layout.height,.1]}/><meshStandardMaterial color="#f7f5f0" transparent opacity={.65}/></mesh>{layout.items.map(item=><Furniture key={item.id} item={item} selected={selected===item.id} onSelect={()=>setSelected(item.id)} onCommit={(position,rotation)=>setLayout(v=>({...v,items:v.items.map(x=>x.id===item.id?{...x,position,rotation}:x)}))} mode={mode} room={layout}/>)}<OrbitControls makeDefault minDistance={2} maxDistance={35} maxPolarAngle={Math.PI/2.03}/></Suspense></Canvas><div className="viewport-note">Drag to orbit · Scroll to zoom · Select an object to edit</div></div>
 <div className="editor-footer"><div><strong>{layout.name||"Untitled room"}</strong><span className="muted"> · {layout.width} × {layout.length} × {layout.height} m</span></div><span className="muted">Manual room editor · Reconstruction in development</span></div></section>
 {notice&&<div className="notice" role="status">{notice}<button onClick={()=>setNotice("")}>Dismiss</button></div>}
 <div className="bottom-row"><div><div className="eyebrow">COMING NEXT</div><h3>Bring your real room into Space Sync</h3><p className="muted">Photo capture, video walkthroughs and AI-powered reconstruction are planned for the next phases.</p></div><div className="coming-icon">⌁</div></div>
 </main></div>;
}
