import { describe, expect, it } from "vitest";
import { canPlace, findPlacement, overlapping, snap, snapRotation, INITIAL, type Item, type Layout } from "./room";
const sofa:Item={id:"a",kind:"sofa",position:[0,0,0],rotation:0};
describe("room geometry",()=>{
 it("snaps to a quarter meter and 15 degrees",()=>{
  expect(snap(.37)).toBe(.25);
  expect(snapRotation(.26)).toBeCloseTo(Math.PI/12);
 });
 it("rejects wall intersections",()=>{
  expect(canPlace(INITIAL,{...sofa,position:[2.45,0,0]})).toBe(false);
 });
 it("detects rotated furniture collisions",()=>{
  expect(overlapping(sofa,{id:"b",kind:"table",position:[.3,0,0],rotation:Math.PI/4})).toBe(true);
  expect(overlapping(sofa,{id:"b",kind:"table",position:[3,0,3],rotation:Math.PI/4})).toBe(false);
 });
 it("finds a valid unoccupied location",()=>{
  const room:Layout={...INITIAL,items:[sofa]};
  const placed=findPlacement(room,"chair","b");
  expect(placed).not.toBeNull();
  expect(canPlace(room,placed!)).toBe(true);
 });
 it("rejects rooms too small for the requested object",()=>{
  const room:Layout={name:"small",width:1,length:1,height:3,items:[]};
  expect(findPlacement(room,"bed","b")).toBeNull();
 });
});
