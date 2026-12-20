"use client";
import { Canvas, type ThreeEvent } from "@react-three/fiber";
import { Grid, OrbitControls, TransformControls } from "@react-three/drei";
import { Suspense, useEffect, useRef, useState } from "react";
import type { Group } from "three";
import CaptureStudio from "../components/CaptureStudio";
import ReconstructedRoomView from "../components/ReconstructedRoomView";
import AlignedScanOverlay from "../components/AlignedScanOverlay";
import { INITIAL, KINDS, SIZE, COLOR, isLayout, canPlace, findPlacement, snap, snapRotation, type Layout, type Item, type Kind } from "../lib/room";

const API=(process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/,"");

function Furniture({item,selected,onSelect,onCommit,mode}:{item:Item;selected:boolean;onSelect:()=>void;onCommit:(next:Item)=>boolean;mode:"translate"|"rotate"}){
 const ref=useRef<Group>(null);
 const dims=SIZE[item.kind];
 const save=()=>{
   const group=ref.current;if(!group)return;
   const next:Item={...item,position:[snap(group.position.x),0,snap(group.position.z)],rotation:snapRotation(group.rotation.y)};
   if(!onCommit(next)){group.position.set(...item.position);group.rotation.set(0,item.rotation,0);}
 };
 const model=<group ref={ref} position={item.position} rotation={[0,item.rotation,0]}
   onPointerDown={(e:ThreeEvent<PointerEvent>)=>{e.stopPropagation();onSelect();}}>
   <mesh castShadow receiveShadow position={[0,dims[1]/2,0]}>
     <boxGeometry args={dims}/><meshStandardMaterial color={COLOR[item.kind]} roughness={.8}/>
   </mesh>
   {item.kind==="sofa"&&<mesh castShadow position={[0,.7,-dims[2]/2+.09]}>
     <boxGeometry args={[dims[0],.65,.16]}/><meshStandardMaterial color="#977b70"/></mesh>}
   {item.kind==="bed"&&<mesh castShadow position={[0,.56,-.65]}>
     <boxGeometry args={[1.4,.15,.45]}/><meshStandardMaterial color="#f7f5f2"/></mesh>}
 </group>;
 return selected?<TransformControls mode={mode}
   showX={mode==="translate"} showY={mode==="rotate"} showZ={mode==="translate"}
   onMouseUp={save}>{model}</TransformControls>:model;
}

export default function Home(){
 const [layout,setLayout]=useState<Layout>(INITIAL);
 const [past,setPast]=useState<Layout[]>([]);
 const [future,setFuture]=useState<Layout[]>([]);
 const [selected,setSelected]=useState<string|null>(null);
 const [mode,setMode]=useState<"translate"|"rotate">("translate");
 const [tab,setTab]=useState<"editor"|"capture">("editor");
 const [reconstructedMesh,setReconstructedMesh]=useState<string|null>(null);
 const [showScanOverlay,setShowScanOverlay]=useState(true);
 const [notice,setNotice]=useState("");
 const [ready,setReady]=useState(false);
 const fileRef=useRef<HTMLInputElement>(null);

 useEffect(()=>{
   try{const raw=localStorage.getItem("space-sync-layout-v1");
      if(raw){const parsed:unknown=JSON.parse(raw);if(isLayout(parsed))setLayout(parsed);}
   }catch{}
   setReady(true);
 },[]);
 useEffect(()=>{if(ready)localStorage.setItem("space-sync-layout-v1",JSON.stringify(layout));},[layout,ready]);

 const commit=(next:Layout)=>{
   setPast(history=>[...history.slice(-39),layout]);setFuture([]);setLayout(next);
 };
 const undo=()=>{if(!past.length)return;setFuture(s=>[layout,...s].slice(0,40));setLayout(past[past.length-1]);setPast(s=>s.slice(0,-1));setSelected(null);};
 const redo=()=>{if(!future.length)return;setPast(s=>[...s,layout].slice(-40));setLayout(future[0]);setFuture(s=>s.slice(1));setSelected(null);};
 const remove=()=>{if(!selected)return;commit({...layout,items:layout.items.filter(x=>x.id!==selected)});setSelected(null);};
 useEffect(()=>{
   const handler=(event:KeyboardEvent)=>{
     const element=event.target as HTMLElement|null;
     if(element?.closest("input,textarea,[contenteditable='true']"))return;
     if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="z"){
       event.preventDefault();if(event.shiftKey)redo();else undo();
     }else if((event.key==="Delete"||event.key==="Backspace")&&selected){
       event.preventDefault();remove();
     }else if(event.key==="Escape")setSelected(null);
   };
   window.addEventListener("keydown",handler);
   return ()=>window.removeEventListener("keydown",handler);
 });
 const add=(kind:Kind)=>{
   const next=findPlacement(layout,kind,crypto.randomUUID());
   if(!next){setNotice("No clear floor space for this furniture. Remove an item or enlarge your room.");return;}
   commit({...layout,items:[...layout.items,next]});setSelected(next.id);setMode("translate");setNotice("");
 };
 const transform=(next:Item)=>{
   if(!canPlace(layout,next)){setNotice("That placement overlaps furniture or crosses a wall. Move the object somewhere clear.");return false;}
   commit({...layout,items:layout.items.map(item=>item.id===next.id?next:item)});setNotice("");return true;
 };
 const dimension=(key:"width"|"length"|"height",raw:string)=>{
   const number=Number(raw);if(!Number.isFinite(number)||number<1||number>20)return;
   const next={...layout,[key]:number};
   if(!next.items.every(item=>canPlace(next,item))){setNotice("Furniture no longer fits. Move or remove it before shrinking the room.");return;}
   commit(next);
 };
 const exportJSON=()=>{
   const url=URL.createObjectURL(new Blob([JSON.stringify(layout,null,2)],{type:"application/json"}));
   const a=document.createElement("a");a.href=url;a.download="space-sync-layout.json";a.click();
   setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
 const importJSON=async(file?:File)=>{
   if(!file)return;
   try{
     if(file.size>1_000_000)throw Error("Layout file is too large");
     const parsed:unknown=JSON.parse(await file.text());
     if(!isLayout(parsed))throw Error("Invalid room layout JSON");
     if(!parsed.items.every(item=>canPlace(parsed,item)))throw Error("Layout contains intersecting or out-of-bounds furniture");
     commit(parsed);setSelected(null);setNotice("Layout imported successfully");
   }catch(e){setNotice(e instanceof Error?e.message:"Import failed");}
 };
 async function saveToBackend(){
   try{
     const savedId=localStorage.getItem("space-sync-room-id");
     let response=await fetch(API+(savedId?"/rooms/"+savedId:"/rooms"),{
       method:savedId?"PUT":"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(layout)
     });
     if(savedId&&response.status===404)response=await fetch(API+"/rooms",{
       method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(layout)
     });
     if(!response.ok)throw Error("API returned "+response.status);
     const stored:{id:string}=await response.json();
     localStorage.setItem("space-sync-room-id",stored.id);
     setNotice("Room saved to the local database");
   }catch{setNotice("Cannot save to FastAPI. Start the backend on port 8000 and retry.");}
 }
 async function loadFromBackend(){
   const id=localStorage.getItem("space-sync-room-id");
   if(!id){setNotice("No database room saved yet. Use Save to database first.");return;}
   try{
     const response=await fetch(API+"/rooms/"+id);
     if(!response.ok)throw Error("Room not found");
     const parsed:unknown=await response.json();
     if(!isLayout(parsed))throw Error("Invalid saved room");
     commit(parsed);setSelected(null);setNotice("Saved database room loaded");
   }catch{setNotice("Cannot load saved room. Check that FastAPI is running.");}
 }
 return <div className="shell">
   <aside className="side">
     <div className="brand"><span className="brand-mark">S</span> Space Sync<span className="brand-dot">.</span></div>
     <p className="muted">Make room for possibility.</p>
     <div className="side-section"><div className="eyebrow">NAVIGATION</div>
       <div className="nav-stack"><button className={tab==="editor"?"nav-button selected":"nav-button"} onClick={()=>setTab("editor")}>◈ &nbsp; 3D Room Studio</button>
         <button className={tab==="capture"?"nav-button selected":"nav-button"} onClick={()=>setTab("capture")}>▧ &nbsp; Room Capture</button></div>
     </div>
     {tab==="editor"&&<><div className="side-section">
       <div className="eyebrow">YOUR WORKSPACE</div>
       <label className="input-label">Room name<input value={layout.name} maxLength={100} onChange={e=>commit({...layout,name:e.target.value})}/></label>
       <div className="eyebrow" style={{marginTop:25}}>DIMENSIONS · METERS</div>
       {(["width","length","height"] as const).map(k=><label className="field" key={k}>
         <span>{k[0].toUpperCase()+k.slice(1)}</span>
         <input aria-label={k} type="number" min="1" max="20" step=".25" value={layout[k]} onChange={e=>dimension(k,e.target.value)}/>
       </label>)}</div>
       <div className="side-section"><div className="eyebrow">FURNITURE LIBRARY</div>
         <p className="muted small">Select a piece to add it. Placement avoids walls and other objects.</p>
         <div className="furniture-list">{KINDS.map(kind=><button className="furniture-button" key={kind} onClick={()=>add(kind)}>
           <span className="furniture-icon">{({sofa:"▰",table:"▤",bed:"▣",chair:"▥",cabinet:"▦"} as Record<Kind,string>)[kind]}</span>
           <span>{kind[0].toUpperCase()+kind.slice(1)}</span><span className="plus">+</span>
         </button>)}</div>
       </div></>}
     <div className="side-bottom"><div className="hint">Private, local-first workspace. Press Ctrl+Z to undo. Your room automatically saves in this browser.</div></div>
   </aside>
   <main className="main">
     <header className="header"><div><div className="eyebrow">SPACE SYNC / {tab==="editor"?"3D STUDIO":"CAPTURE STUDIO"}</div>
       <h1>{tab==="editor"?"Design your space":"Capture your space"}<span className="brand-dot">.</span></h1>
       <p className="muted">{tab==="editor"?"A fresh perspective on the room you call yours.":"Start with real photos and turn them into structured visual data."}</p></div>
       {tab==="editor"&&<div className="header-actions">
         <button onClick={()=>fileRef.current?.click()}>Import JSON</button>
         <input ref={fileRef} type="file" accept=".json,application/json" hidden onChange={e=>{void importJSON(e.target.files?.[0]);e.target.value="";}}/>
         <button onClick={()=>void loadFromBackend()}>Load from database</button>
         <button onClick={()=>void saveToBackend()}>Save to database</button>
         <button className="primary" onClick={exportJSON}>Export layout</button>
       </div>}
     </header>
     {tab==="capture"?<CaptureStudio
       onOpenMesh={(denseId)=>{setReconstructedMesh(denseId);setTab("editor");}}
       onApplyRoom={(room)=>{
         if(!isLayout(room)){setNotice("Generated room dimensions are invalid.");return;}
         commit(room);setSelected(null);setReconstructedMesh(null);setShowScanOverlay(true);setTab("editor");
         setNotice("Editable room created from the scan. Verify dimensions before decorating. Use Save to database to keep it.");
       }}
     />:<>
       {reconstructedMesh?<ReconstructedRoomView denseId={reconstructedMesh} onClose={()=>setReconstructedMesh(null)}/>:<section className="editor">
         <div className="editor-toolbar"><div className="toolgroup"><span className="status-dot"/><span>LIVE 3D EDITOR</span>
           <span className="separator"/>
           <button className={mode==="translate"?"active":""} onClick={()=>setMode("translate")}>Move</button>
           <button className={mode==="rotate"?"active":""} onClick={()=>setMode("rotate")}>Rotate</button>
           <button disabled={!past.length} onClick={undo}>Undo</button><button disabled={!future.length} onClick={redo}>Redo</button>
           {layout.source&&<button className={showScanOverlay?"active":""} onClick={()=>setShowScanOverlay(v=>!v)}>{showScanOverlay?"Hide scan overlay":"Show scan overlay"}</button>}
         </div><div className="toolgroup"><span>{layout.items.length} objects</span>
           <button disabled={!selected} onClick={remove}>Delete selected</button>
           <button onClick={()=>setSelected(null)}>Deselect</button>
         </div></div>
         <div className="viewport"><Canvas shadows camera={{position:[8,7,9],fov:48}} onPointerMissed={()=>setSelected(null)}>
           <color attach="background" args={["#edf2f8"]}/><ambientLight intensity={1.7}/>
           <directionalLight castShadow position={[4,9,5]} intensity={2.2} shadow-mapSize={[1024,1024]}/>
           <Suspense fallback={null}>
             <Grid infiniteGrid sectionColor="#c4cedd" cellColor="#d9e1eb" fadeDistance={35}/>
             <mesh receiveShadow position={[0,-.075,0]}><boxGeometry args={[layout.width,.15,layout.length]}/><meshStandardMaterial color="#e7ded3"/></mesh>
             <mesh position={[-layout.width/2,layout.height/2,0]}><boxGeometry args={[.1,layout.height,layout.length]}/><meshStandardMaterial color="#f7f5f0" transparent opacity={.65}/></mesh>
             <mesh position={[0,layout.height/2,-layout.length/2]}><boxGeometry args={[layout.width,layout.height,.1]}/><meshStandardMaterial color="#f7f5f0" transparent opacity={.65}/></mesh>
             {layout.source&&showScanOverlay&&<AlignedScanOverlay source={layout.source}/>}
             {layout.items.map(item=><Furniture key={item.id} item={item} selected={selected===item.id} onSelect={()=>setSelected(item.id)} onCommit={transform} mode={mode}/>)}
             <OrbitControls makeDefault minDistance={2} maxDistance={35} maxPolarAngle={Math.PI/2.03}/>
           </Suspense>
         </Canvas><div className="viewport-note">Drag to orbit · Scroll to zoom · Select furniture · 25 cm snapping</div></div>
         <div className="editor-footer"><div><strong>{layout.name||"Untitled room"}</strong>
           <span className="muted"> · {layout.width} × {layout.length} × {layout.height} m</span></div>
           <span className="muted">{layout.source?"Measured scan reference · verify fit": "Collision-aware editing · Local-first"}</span></div>
       </section>}
       <div className="bottom-row"><div><div className="eyebrow">NEXT: CAPTURE YOUR ACTUAL ROOM</div>
         <h3>Reconstruct from photos and video</h3><p className="muted">Use Room Capture to upload photos or a walkthrough and inspect extracted frames.</p></div>
         <button className="primary" onClick={()=>setTab("capture")}>Open Room Capture</button>
       </div>
     </>}
     {notice&&<div className="notice" role="status">{notice}<button onClick={()=>setNotice("")}>Dismiss</button></div>}
   </main>
 </div>;
}
