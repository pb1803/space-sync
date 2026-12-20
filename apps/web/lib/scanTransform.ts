import { Matrix4, Vector3 } from "three";
import type { ScanProvenance } from "./room";

/** Convert arbitrary COLMAP XYZ into an x/y/z metric room basis.
 * X: projected room width, Y: confirmed floor-up, Z: projected room length.
 * The raw COLMAP scene is centered on the estimated floor footprint.
 */
export function scanToRoomMatrix(source: ScanProvenance): Matrix4 {
  const origin=source.origin_xyz_colmap;
  const x=source.width_axis_xyz;
  const y=source.up_axis_xyz;
  const z=source.length_axis_xyz;
  const scale=source.meters_per_unit;
  const projected=(axis:number[])=>-scale*axis.reduce((total,v,i)=>total+v*origin[i],0);
  return new Matrix4().set(
    scale*x[0],scale*x[1],scale*x[2],projected(x),
    scale*y[0],scale*y[1],scale*y[2],projected(y),
    scale*z[0],scale*z[1],scale*z[2],projected(z),
    0,0,0,1,
  );
}

export function scanPointToRoom(source:ScanProvenance,point:[number,number,number]):[number,number,number]{
  const vector=new Vector3(...point).applyMatrix4(scanToRoomMatrix(source));
  return [vector.x,vector.y,vector.z];
}
