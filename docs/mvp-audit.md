# Space Sync — MVP implementation audit (23 December 2026)

**Scope:** Existing repository `pb1803/space-sync`. The purpose of this audit is to finalize a technically credible local-first engineering project, not claim a solved single-photo-to-room research problem.

## A. Verified/automated MVP

- [x] Next.js + React Three Fiber manual 3D room editor with dimensions, floor/walls, five stylized furniture types, snapping, undo/redo and client-side collision checks.
- [x] FastAPI room create/update/read/delete with SQLite, JSON layout exchange and local browser autosave.
- [x] Backend checks furniture collision, room bounds, duplicate IDs and invalid elevations to preserve valid persisted layouts.
- [x] Photo/video upload, frame preprocessing, quality warnings and local gallery.
- [x] OpenCV image-overlap graph and explicit "poor reconstruction" messages.
- [x] SQLite job metadata and startup cleanup of jobs interrupted by process restarts.
- [x] API tests, geometry math tests, frontend unit checks, TypeScript and production build on GitHub Actions.

**Verification scope:** These are deterministic program and test claims; they do not certify a convincing photo-derived room.

## B. Implemented, but experimental

- [~] COLMAP SfM/MVS/Poisson surface reconstruction: native processes are invoked locally and exported; the prior 12-photo real-room test registered only 7 photos and produced a poor/unrecognizable model.
- [~] Single-image Depth Anything V2: pretrained relative depth and photo-textured visible-surface 2.5D, not unseen 3D geometry; GPU/native-quality evaluation pending.
- [~] Depth Anything 3 Small/Base: local adapter, camera-pose/depth projection and GLB/PLY export from 1–6 images; pretrained model inference/VRAM measurements on target GPU pending.
- [~] RANSAC floor/wall plane candidates: geometrical suggestions only; manual floor confirmation and measured reference necessary for estimated rectangular room.
- [~] Scan overlay in editor: displayed reference GLB; not editable reconstruction topology.

## C. Required for a *reliable automatic reconstruction* MVP

- [ ] Confirm pretrained Depth Anything 3 Small loads and successfully processes 1, 2 and 4 real photographs on RTX 3050 6 GB.
- [ ] Compare Small versus Base using identical frames, input resolution and hardware; record actual memory, errors and duration.
- [ ] Demonstrate a recognizable room structure from the user's real photos with multiple camera views (not arbitrary specks or wavy depth alone).
- [ ] Measure reconstructed width/length/height against independently taped measurements for at least one room.
- [ ] Correct floor/wall identification failures, pose discontinuities and occluded regions with guided review.
- [ ] Verify native GLB export/viewer and persistence on Windows laptop, including restart/error cases.

If these remain incomplete, describe the project as a **working editor plus experimental reconstruction research prototype**, not a production-ready automatic room scanner.

## D. Bugs and reliability improvements

- [x] No meaningful warning when sparse SfM results had poor camera/point coverage → warnings and acknowledgment before dense meshing.
- [x] Large uploaded photographs were unnecessarily downscaled for reconstruction → preserve 2,560px reconstruction frames and separate 960px gallery previews.
- [x] Python checker failed with PowerShell quoting syntax errors → uses pip package detection.
- [x] Interrupted in-process reconstruction could leave persisted jobs "queued"/"running" indefinitely → mark as failed on restart, keep captures and let the user retry.
- [x] Browser-only furniture collision checks allowed invalid layouts via direct API → backend oriented-bounding-box validation with tests.
- [x] README previously implied some planned features were already operational → status now distinguishes CI coverage from real-room acceptance.

## E. Postpone: nonessential scope

- [ ] Automatic global stitching across 12–30 DA3 frames, photorealistic splats and advanced neural texture baking.
- [ ] Automatic doors/windows, semantic object category/placement and freeform irregular room topology.
- [ ] Authentication, team workspaces, cloud storage, GPU deployment and paid worker management.
- [ ] Realistic branded furniture assets or commercial marketplace integration.
- [ ] Public always-on inference: privacy, resource budget, model size and demand aren't validated.

## F. Deployment decision

**Local Windows laptop demonstration is the supported path** for now. React/Next.js could be hosted independently, but a public site disconnected from the GPU-backed FastAPI server cannot honestly demonstrate image-to-3D reconstruction. No user-accessible deployment URL is verified. Repo screenshots must be collected from a genuine local run, not generated mockups.

## G. Evidence

- `evals/data/colmap_2026-12-23_user_capture.json`: real user-reported COLMAP baseline, 7/12 and 1,587 points.
- `evals/README.md`: numerical evaluation protocol and commands.
- `apps/api/scripts/benchmark_da3.py`: repeatable per-model GPU/memory run.
- `evals/summarize_da3.py`: aggregation of actual benchmark results, no fabricated values.
- `.github/workflows/ci.yml`: current unit, API, type and build gates.

**Current critical blocker:** Real native room-quality evaluation on the RTX 3050. Automated synthetic data is not a substitute.
