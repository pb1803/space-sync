"use client";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { useEffect, useMemo } from "react";
import { BufferGeometry, Float32BufferAttribute } from "three";

export type CameraPose = {
  image_id: number;
  filename: string;
  center: [number, number, number];
  rotation_quaternion_wxyz: [number, number, number, number];
};
export type SparseCloud = {
  total_points: number;
  points: number[][];
  cameras: CameraPose[];
  note: string;
};

function Geometry({cloud}:{cloud:SparseCloud}) {
  const {points, cameraCenters, geometry} = useMemo(()=>{
    const vertices = cloud.points.filter(point=>point.length===6 && point.every(Number.isFinite));
    const positions = [...vertices.map(p=>p.slice(0,3)), ...cloud.cameras.map(c=>c.center)];
    const min = [0,1,2].map(axis=>Math.min(...positions.map(p=>p[axis])));
    const max = [0,1,2].map(axis=>Math.max(...positions.map(p=>p[axis])));
    const center = min.map((n,i)=>(n+max[i])/2);
    const span = Math.max(0.001, ...max.map((n,i)=>n-min[i]));
    const scale = 6/span;
    const attributes = new Float32Array(vertices.length*3);
    const colors = new Float32Array(vertices.length*3);
    vertices.forEach((v,i)=>{
      for(let j=0;j<3;j++){
        attributes[3*i+j]=(v[j]-center[j])*scale;
        colors[3*i+j]=v[j+3]/255;
      }
    });
    const built = new BufferGeometry();
    built.setAttribute("position",new Float32BufferAttribute(attributes,3));
    built.setAttribute("color",new Float32BufferAttribute(colors,3));
    const centers=cloud.cameras.map(c=>c.center.map((n,i)=>(n-center[i])*scale) as [number,number,number]);
    return {points:vertices,cameraCenters:centers,geometry:built};
  },[cloud]);
  useEffect(()=>()=>geometry.dispose(),[geometry]);
  return <>
    <points geometry={geometry}><pointsMaterial vertexColors size={0.045} sizeAttenuation /></points>
    {cameraCenters.map((position,i)=><mesh key={cloud.cameras[i]?.image_id??i} position={position}>
      <sphereGeometry args={[0.085,10,10]}/><meshBasicMaterial color="#ef9f57"/>
    </mesh>)}
    <axesHelper args={[1.6]}/>
  </>;
}

export default function SparseCloudViewer({cloud}:{cloud:SparseCloud}){
  if(cloud.points.length===0)return <div className="sfm-empty">No sparse points available for display.</div>;
  return <div className="sfm-viewer">
    <Canvas camera={{position:[8,7,9], fov:52}}>
      <color attach="background" args={["#131c2b"]}/>
      <ambientLight intensity={1}/>
      <Geometry cloud={cloud}/>
      <OrbitControls makeDefault minDistance={0.5} maxDistance={45}/>
    </Canvas>
    <div className="sfm-caption">Orbit to inspect · Orange dots = reconstructed camera positions · Colors = observed image features</div>
  </div>;
}
