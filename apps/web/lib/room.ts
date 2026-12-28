export type Kind = "sofa" | "table" | "bed" | "chair" | "cabinet";
export type Item = { id: string; kind: Kind; position: [number, number, number]; rotation: number };
export type ScanProvenance = {
  dense_id:string;floor_plane_id:number;meters_per_unit:number;measured_distance_m:number|null;
  scale_basis?:"measured"|"approximate_user_dimensions";
  model_kind?:"dense"|"neural";
  origin_xyz_colmap:[number,number,number];
  width_axis_xyz:[number,number,number];
  up_axis_xyz:[number,number,number];
  length_axis_xyz:[number,number,number];
};
export type Layout = {
  name:string;width:number;length:number;height:number;items:Item[];
  source?:ScanProvenance|null;
};
export const INITIAL: Layout = { name: "My first room", width: 5, length: 6, height: 3, items: [] };
export const SIZE: Record<Kind, [number,number,number]> = {
  sofa: [2.1,.8,.85], table:[1.3,.75,1], bed:[1.9,.5,2.1], chair:[.65,.9,.65], cabinet:[1.2,1.7,.5]
};
export const COLOR: Record<Kind, string> = {
  sofa:"#b99183", table:"#b6a083", bed:"#b3a7cc", chair:"#88a7c4", cabinet:"#c8b394"
};
export const KINDS: Kind[] = ["sofa","table","bed","chair","cabinet"];
export const STEP = .25;

export function isLayout(v:unknown): v is Layout {
  if(!v || typeof v!=="object")return false;
  const x=v as Layout;
  const source=x.source;
  const validSource=source==null||(
    (source.model_kind===undefined||source.model_kind==="dense"||source.model_kind==="neural") &&
    typeof source.dense_id==="string" &&
    Number.isInteger(source.floor_plane_id) && source.floor_plane_id>=0 &&
    Number.isFinite(source.meters_per_unit) && source.meters_per_unit>0 &&
    (source.scale_basis==="approximate_user_dimensions"
       ? source.measured_distance_m===null
       : Number.isFinite(source.measured_distance_m) && (source.measured_distance_m??0)>0) &&
    ["origin_xyz_colmap","width_axis_xyz","up_axis_xyz","length_axis_xyz"].every(key=>{
      const coords=source[key as keyof ScanProvenance];
      return Array.isArray(coords)&&coords.length===3&&coords.every(Number.isFinite);
    })
  );
  return validSource && typeof x.name==="string" && x.name.length<=100
    && [x.width,x.length,x.height].every(n=>typeof n==="number" && Number.isFinite(n) && n>=1 && n<=20)
    && Array.isArray(x.items) && x.items.length<=300
    && x.items.every(i=>typeof i.id==="string" && KINDS.includes(i.kind)
      && Array.isArray(i.position) && i.position.length===3
      && i.position.every(n=>typeof n==="number"&&Number.isFinite(n))
      && typeof i.rotation==="number"&&Number.isFinite(i.rotation));
}

function corners(item:Item):[number,number][] {
  const [w,,l]=SIZE[item.kind];
  const c=Math.cos(item.rotation),s=Math.sin(item.rotation);
  return ([-1,1] as const).flatMap(x=> ([-1,1] as const).map(z=>{
    const dx=x*w/2,dz=z*l/2;
    return [item.position[0] + dx*c + dz*s, item.position[2] - dx*s + dz*c] as [number,number];
  }));
}
function project(vertices:[number,number][],axis:[number,number]):[number,number] {
  const values=vertices.map(([x,z])=>x*axis[0]+z*axis[1]);
  return [Math.min(...values),Math.max(...values)];
}
export function overlapping(a:Item,b:Item): boolean {
  const ac=corners(a),bc=corners(b);
  const axes:[number,number][]=[
    [Math.cos(a.rotation),-Math.sin(a.rotation)],[Math.sin(a.rotation),Math.cos(a.rotation)],
    [Math.cos(b.rotation),-Math.sin(b.rotation)],[Math.sin(b.rotation),Math.cos(b.rotation)],
  ];
  return axes.every(axis=>{
    const [amin,amax]=project(ac,axis),[bmin,bmax]=project(bc,axis);
    return Math.min(amax,bmax)-Math.max(amin,bmin)>0.02;
  });
}
export function canPlace(room:Layout,item:Item):boolean {
  if(corners(item).some(([x,z])=>Math.abs(x)>room.width/2+1e-6||Math.abs(z)>room.length/2+1e-6))return false;
  return room.items.every(other=>other.id===item.id||!overlapping(item,other));
}
export function snap(value:number, step=STEP){ return Math.round(value/step)*step; }
export function snapRotation(value:number){ const step=Math.PI/12; return Math.round(value/step)*step; }
export function findPlacement(room:Layout,kind:Kind,id:string): Item|null {
  const candidates:[[number,number],...Array<[number,number]>]=[[0,0]];
  for(let z=-room.length/2;z<=room.length/2;z+=STEP)
    for(let x=-room.width/2;x<=room.width/2;x+=STEP)
      candidates.push([snap(x),snap(z)]);
  candidates.sort((a,b)=>(a[0]*a[0]+a[1]*a[1])-(b[0]*b[0]+b[1]*b[1]));
  for(const [x,z] of candidates){
    const item:Item={id,kind,position:[x,0,z],rotation:0};
    if(canPlace(room,item))return item;
  }
  return null;
}
