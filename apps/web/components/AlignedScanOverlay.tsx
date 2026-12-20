"use client";

import { useEffect, useMemo } from "react";
import { useGLTF } from "@react-three/drei";
import { DoubleSide, Group, Material, Matrix4, Mesh } from "three";
import type { ScanProvenance } from "../lib/room";

const API=(process.env.NEXT_PUBLIC_API_URL||"http://127.0.0.1:8000").replace(/\/$/,"");

/** One-way visualization of an imported GLB in the metric editor coordinates.

This is a translucent reference, not editable room topology. Furniture is still
placed on the separate parametric floor. The transform is derived from the
user-confirmed floor and the physical-distance calibration.
*/
export default function AlignedScanOverlay({source}:{source:ScanProvenance}){
  const gltf=useGLTF(API+"/dense/"+source.dense_id+"/mesh.glb");
  const {object,alignment,ownedMaterials}=useMemo(()=>{
    const object=gltf.scene.clone(true) as Group;
    const ownedMaterials:Material[]=[];
    object.traverse(child=>{
      const mesh=child as Mesh;
      if(!mesh.isMesh)return;
      const fade=(material:Material)=>{
        const result=material.clone();
        result.transparent=true;
        result.opacity=.23;
        result.depthWrite=false;
        result.side=DoubleSide;
        ownedMaterials.push(result);
        return result;
      };
      mesh.material=Array.isArray(mesh.material)
        ?mesh.material.map(fade)
        :fade(mesh.material);
      // Overlay is just a reference: it must not block furniture selections.
      mesh.raycast=()=>{};
    });
    const origin=source.origin_xyz_colmap;
    const x=source.width_axis_xyz;
    const y=source.up_axis_xyz;
    const z=source.length_axis_xyz;
    const scale=source.meters_per_unit;
    const projected=(axis:number[])=>-scale*axis.reduce((sum,v,i)=>sum+v*origin[i],0);
    const alignment=new Matrix4().set(
      scale*x[0],scale*x[1],scale*x[2],projected(x),
      scale*y[0],scale*y[1],scale*y[2],projected(y),
      scale*z[0],scale*z[1],scale*z[2],projected(z),
      0,0,0,1,
    );
    return {object,alignment,ownedMaterials};
  },[gltf.scene,source]);
  useEffect(()=>()=>ownedMaterials.forEach(material=>material.dispose()),[ownedMaterials]);
  return <group matrix={alignment} matrixAutoUpdate={false}>
    <primitive object={object}/>
  </group>;
}
