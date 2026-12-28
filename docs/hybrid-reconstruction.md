# Hybrid reconstruction: first quality-gated implementation

This is a **local evaluation workflow**, not a claim of photorealistic room capture.
It complements, rather than replaces, the existing DA3 Small multi-batch preview.

## Why this exists

The real 12-photo DA3 test generated a GLB, but the viewed geometry was folded
and fragmented. Its report showed batch reprojection medians of 9.64, 4.37,
9.17, 28.98, and 14.35 pixels. A successful GLB export was not proof of
room quality.

The new `evaluate_hybrid_room` workflow checks global camera geometry using
COLMAP, runs COLMAP dense MVS **only if that sparse model passes a gate**,
estimates room planes, and optionally proposes a dimensioned editable room
for user review. Its depth source is currently **COLMAP stereo**, not yet
DA3-to-COLMAP depth registration. That integration requires further work.

## Windows (from apps/api)

Ensure COLMAP is installed and discoverable in PATH, or set
`$env:SPACE_SYNC_COLMAP_BIN` to your existing `COLMAP.bat` path. The
pre-existing virtual environment needs OpenCV, NumPy, Open3D, trimesh and
the API dependencies.

```powershell
cd E:\resume\space-sync\space-sync\apps\api
.\.venv\Scripts\python.exe -m scripts.evaluate_hybrid_room --photos "uploads\3af7044c-fca1-43f2-b4a1-e1a931061aee" --out hybrid-evaluation --quality low_vram
```

This may run SIFT feature extraction, exhaustive matching, sparse mapping,
PatchMatch stereo and stereo fusion. It is substantially heavier than a
DA3 Small 4-view inference. For SIFT GPU compatibility issues, add
`--cpu-sift`; dense PatchMatch still needs a CUDA-enabled COLMAP build.

The output `hybrid-evaluation/hybrid-evaluation.json` records the *actual*
camera registration and any blocker. Output
`hybrid-evaluation/colmap-sparse/model_txt/` contains COLMAP poses.
If the quality gate passes and dense stereo completes, compare
`hybrid-evaluation/colmap-dense/reconstructed-room.glb` visually with
original photographs; the GLB is **not** automatically marked accurate.

The initial conservative gate requires at least **75% camera registration**,
**500 reconstructed sparse points**, and **mean sparse reprojection <=3 px**.
These are *engineering acceptance thresholds*, not learned or validated
physical accuracy guarantees. If it blocks, inspect
`camera_quality.unregistered_photo_names` plus
`camera_quality.source_photo_mapping` in the JSON report.
Avoid forcing low-confidence frames into an apparently valid room. The
`--force-dense` debugging override is explicitly opt-in.

If planes are detected, inspect `room-planes.json` and identify the actual
floor plane (the largest plane is **not always the floor**). With approximate
dimensions, rerun with:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_hybrid_room --photos "uploads\3af7044c-fca1-43f2-b4a1-e1a931061aee" --out hybrid-evaluation --quality low_vram --width 4 --length 5 --height 2.8 --floor-id 0
```

**Replace** dimensions and floor-id with your own values after reviewing the
plane candidates. This produces `editable-room-proposal.json` for review,
not a guaranteed measured geometry or automatic furniture recognition.
Running the same output directory repeatedly may be unsupported by COLMAP;
use a fresh `--out` directory for a new evaluation.

## Scope and next milestone

- Implemented: global SfM as common camera reference; quality gating;
  COLMAP dense geometry using registered cameras; structural plane analysis;
  reviewed editable-room proposal.
- Still to implement and validate: DA3 predicted depth registered against
  COLMAP camera poses, multiview visibility fusion, robust Manhattan
  floor/wall reconstruction, object extraction and reliable placement.
- Not yet proven: this user's 12-photo set passes the camera gate, accurate
  visual geometry, physical dimensions or useful furniture recognition.

Keep the working DA3 evaluation, API and room editor unchanged while the
hybrid path is benchmarked. Do not publish visual/accuracy claims from CI
unit tests alone.
