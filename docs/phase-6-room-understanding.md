# Phase 6 — Room Understanding and Calibrated Editable Rooms

## Purpose

Convert a previously generated **real** Phase 5 dense COLMAP point cloud and GLB into a user-reviewed, approximately measured rectangular room layout. Do not claim that a mesh alone reveals metric dimensions or a gravity direction.

## Pipeline

\`\`\`text
Photo / video upload
   └─ Phase 3 OpenCV frames and quality warnings
       └─ Phase 4 COLMAP camera poses and sparse SfM
           └─ Phase 5 dense stereo → fused.ply → clean-mesh.ply → reconstructed-room.glb
               └─ Phase 6 RANSAC candidates from fused.ply
                   └─ User selects FLOOR (not automatic)
                   └─ User clicks 2 GLB points + enters measured distance
                       └─ Scale meters / SfM units
                       └─ Room-up and wall-normal axis basis
                       └─ Floor footprint + ceiling-height estimates
                       └─ Review and correct dimensions
                           └─ Editable parametric room + optional aligned GLB reference
\`\`\`

## Main backend files

- \`apps/api/app/room_understanding.py\`: native Open3D point-cloud RANSAC, candidate footprints, calibration, and semantic-orientation labels.
- \`apps/api/app/room_analysis_jobs.py\`: queued/running/completed/failed SQLite job lifecycle, shared single-worker execution with COLMAP.
- \`apps/api/app/main.py\`: endpoints for candidate analysis and room proposals; optional \`ScanProvenance\` saved with room records.
- \`apps/api/tests/test_room_understanding.py\`: deterministic plane/calibration math, API lifecycle, invalid-reference checks.
- \`apps/api/tests/test_room_understanding_native.py\`: opt-in real Open3D segmentation smoke test using generated synthetic cuboid surfaces.

## Main frontend files

- \`RoomUnderstandingPanel.tsx\`: explicit floor choice, two raycast landmarks, distance entry, dimensions review, and confirmation.
- \`ReconstructedRoomView.tsx\`: GLB picker, optional raycast reference markers and selected-plane outline.
- \`AlignedScanOverlay.tsx\`: faded mesh in the editing scene with no raycast interception of furniture.
- \`lib/scanTransform.ts\`: COLMAP coordinate-to-room metric matrix; unit tested in \`scanTransform.test.ts\`.
- \`lib/room.ts\`: optional source provenance with dense job ID, calibrated dimensions, floor choice, and basis.

## Coordinate transform

Let \`p\` be a point from the GLB in raw COLMAP units. Let \`o\` be the estimated center of the visible floor footprint, and \`x\`, \`u\`, \`z\` an orthonormal, right-handed basis where \`u\` is user-confirmed floor-up. With a scale \`s\` meters per COLMAP unit:

\`\`\`text
editor_point = s * [
    dot(p - o, x),
    dot(p - o, u),
    dot(p - o, z)
]
\`\`\`

We require two 3D points \`a\`, \`b\` chosen by the user and their measured physical straight-line distance \`L_m\`:

\`\`\`text
s = L_m / ||b - a||
\`\`\`

With one measured reference, the scale is determined but still depends on the user's ability to pick the correct 3D points and the quality of the reconstruction.

## Floor and wall heuristics

- Plane RANSAC returns **geometry candidates**, not authoritative semantic labels.
- The user explicitly selects the true floor. A dominant planar patch might be a wall, ceiling or tabletop.
- Up direction is chosen based on scene point distribution relative to the chosen plane. The user can invert it.
- Normals nearly perpendicular to up are labeled \`wall_candidate\`; parallel elevated planes can be \`ceiling_candidate\`.
- Room dimensions are estimated from the cropped planar floor support and the vertical scene span; therefore missing floors or ceilings may bias the result.
- The editor accepts only dimensions 1–20 m. Invalid calibration is rejected with an actionable explanation rather than silently clamped.

## Risks and deferred work

- Rectangular geometry only: nonrectangular floor plans need more advanced topology.
- Floor/wall classification is geometric, not neural semantic segmentation.
- Open3D Poisson surfaces can contain hallucinated or unsupported fill regions.
- Transparent GLB overlay is **view-only**; editing furniture continues in a separate room parameterization.
- Occluded walls, reflective surfaces, weak texture, scale error, camera calibration error, and partial floor observation can all degrade accuracy.
- Background jobs are local single-process; full crash recovery, real cancellation, secure multi-user processing, and GPU scheduling require further engineering.
- Automated CI tests verify data contracts and math, but **not** real-room accuracy or RTX 3050 CUDA throughput.

## First real-device acceptance test

Run after installing COLMAP CUDA and \`requirements-dense.txt\`.

1. Capture a small rectangular room with 12–25 sharp overlapping photos in daylight. Include all wall/floor edges.
2. Measure two clearly identifiable points about 1–3 m apart with a tape measure.
3. Complete sparse and dense reconstruction using the **low_vram** preset on RTX 3050.
4. Analyze surfaces; compare candidate plane outlines with real floor.
5. Select floor; pick the measured points; enter their physical distance.
6. Confirm estimated room dimensions after comparing them with a tape measure.
7. Open generated room in editor, toggle the translucent scan overlay, and add a chair/bed.
8. Verify placement, layout undo/redo, saving to SQLite, and reload.
9. Record actual reconstruction timings, VRAM peak, failure counts and dimension errors (absolute and percentage), not fabricated demo statistics.

If test results show unreliable floor dimensions, prioritize a guided four-corner floor-annotation correction mode before presenting automatic room estimates as a resume claim.
