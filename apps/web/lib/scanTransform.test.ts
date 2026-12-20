import { describe, expect, it } from "vitest";
import { isLayout, type ScanProvenance } from "./room";
import { scanPointToRoom, scanToRoomMatrix } from "./scanTransform";

const source:ScanProvenance={
  dense_id:"00000000-0000-0000-0000-000000000001",
  floor_plane_id:0,
  meters_per_unit:2,
  measured_distance_m:4,
  origin_xyz_colmap:[10,20,30],
  width_axis_xyz:[1,0,0],
  up_axis_xyz:[0,1,0],
  length_axis_xyz:[0,0,1],
};

describe("scan calibration transform",()=>{
  it("places the confirmed floor origin at editor (0,0,0)",()=>{
    expect(scanPointToRoom(source,[10,20,30])).toEqual([0,0,0]);
  });
  it("converts both horizontal positions and height into meters",()=>{
    expect(scanPointToRoom(source,[12,22,31])).toEqual([4,4,2]);
  });
  it("handles rotated COLMAP axes without assuming Y is up",()=>{
    const rotated:ScanProvenance={
      ...source,
      origin_xyz_colmap:[0,0,0],
      width_axis_xyz:[0,0,-1],
      up_axis_xyz:[0,1,0],
      length_axis_xyz:[1,0,0],
      meters_per_unit:1,
    };
    expect(scanPointToRoom(rotated,[3,2,-4])).toEqual([4,2,3]);
    expect(scanToRoomMatrix(rotated).determinant()).toBeCloseTo(1);
  });
  it("accepts valid scan provenance and rejects malformed geometry",()=>{
    const room={
      name:"Scan result",width:4,length:5,height:3,items:[],source,
    };
    expect(isLayout(room)).toBe(true);
    expect(isLayout({...room,source:{...source,width_axis_xyz:[0,0]}})).toBe(false);
  });
});
