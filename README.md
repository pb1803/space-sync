# Space Sync

**Space Sync** is a local-first interactive room editor and photo/video capture preprocessing prototype. It is designed to grow into an AI-powered 3D reconstruction and interior design platform.

## Status — phases 1–6

- Phase 1: Next.js/TypeScript frontend, FastAPI + SQLite backend, CI and unit tests.
- Phase 2: React Three Fiber editor, parametric walls and floor, five placeholder furniture shapes, move/rotate gizmos, 25 cm translation snap, 15 degree rotation snap, collision and room-boundary validation, undo/redo, local auto-save, JSON import/export and optional explicit backend sync.
- Phase 3: upload 1–30 overlapping photos **or** one video; validate extensions and file signatures; bound upload sizes; save originals locally; extract up to 24 frames, downscale previews; compute blur and brightness checks; view capture gallery and delete local captures.
- Phase 4: COLMAP SIFT feature extraction and exhaustive matching, incremental Structure-from-Motion, registered camera poses, sparse 3D colored feature points, OpenCV adjacent-view diagnostics, SQLite-backed progress jobs, 3D sparse viewer, model ZIP export. Native COLMAP execution on the RTX 3050 still requires local hardware testing.
- Phase 5: dense multiview stereo and GPU depth maps, COLMAP stereo fusion, Open3D point cleanup and Poisson surface meshing, PLY and GLB export, persistent job progress, 3D mesh previews in Room Capture and the 3D Studio. **RTX 3050/real-room acceptance test is still pending**; CI uses mocked native tools.
- Phase 6: Open3D RANSAC geometric plane detection, explicit floor confirmation, wall/ceiling candidate classification, user-measured metric calibration, reviewed editable rectangular room layout, provenance-preserving backend save, and transparent mesh overlay aligned to the editable editor. **Real-world accuracy is not yet validated.**
- Reconstruction v2: photo overlap preflight, enhanced SIFT settings, sparse/dense quality warnings, optional local Depth Anything V2 single-photo **2.5D** preview with texture and GLB export. **Full room recovery from one photograph is not possible** with these methods. This is not a custom-trained model; native inference acceptance testing is pending.
- **Not implemented:** robust freeform polygonal room-topology editing, automatic door/window detection, photorealistic texture baking, realistic furniture asset library, authentication, or public deployment.

The editor starts with manual room dimensions. Uploaded captures can produce a **sparse point cloud and camera poses** followed by **dense depth maps, a fused cloud, and a viewable mesh** when COLMAP CUDA and Open3D are installed. A user-confirmed, physically calibrated scan can now generate an **estimated editable rectangular room** with a translucent aligned mesh reference. This is not direct manipulation of the reconstructed triangle mesh; users must review and correct geometry. Room persistence uses SQLite, whereas images/videos are stored in a local folder. There is no external paid AI service.

## Hybrid Neural Reconstruction (Depth Anything 3)

The new **Hybrid Engine** path is integrated into Room Capture. It predicts local DA3 Small/Base depth and camera poses, triangulates actual visible surface patches into colored GLB geometry, produces a point-cloud PLY, and reuses user-confirmed floor/metric calibration to create an editable rectangular room with a scan overlay.

**Stages implemented in code:** reproducible Small/Base benchmark runner; multi-view neural scene preview (one aligned batch, up to six views); user-guided planar room extraction; editable room + source provenance. **Still unverified on the RTX 3050:** actual DA3 model loading, inference memory, quality and realistic room fidelity. Up to six jointly processed views are supported; complete 12–30-frame global stitching is still future research. Our OpenCV overlap analysis found disconnected groups in the 12 sample photographs, which is one reason earlier COLMAP reconstruction was incomplete.

Read **[the hybrid engine and benchmark guide](docs/hybrid-neural-pipeline.md)** before testing. The official public DA3 Small/Base checkpoints are used locally; no paid cloud inference API is required.

## Reconstruction Engine v2: Photo-to-3D quality work

**After a real-room test registered only 7/12 cameras (1,587 sparse points), the reconstruction was correctly classified as incomplete.** CI passing alone cannot certify model quality.

The updated system now provides two deliberately distinct routes:
1. **Single-photo 2.5D AI:** Local pretrained Depth Anything V2 Small estimates relative depth and generates a photo-textured, navigable GLB of visible surfaces. This is NOT the geometry of an entire room and does not contain metric dimensions. Install optional `apps/api/requirements-inference.txt`. Model weights download on first use and then inference stays local.
2. **Multi-photo 3D:** Preserve higher-resolution SfM images, inspect a geometric overlap graph, adapt SIFT and matching options to COLMAP version, and show explicit sparse and dense quality warnings before presenting incomplete geometry as a room.

See **[Reconstruction Engine v2 guide](docs/reconstruction-engine-v2.md)** for installation, behavior, API routes, acceptance tests, and limitations. Existing photos can be reused for the single-photo view; an improved real-room reconstruction still requires overlapping translated camera positions and native validation.

## First laptop integration test

**Ready to test on Windows with RTX 3050.** Use the [first-laptop test guide](docs/first-laptop-test.md) for the COLMAP CUDA installer, Python 3.12, Open3D, photo capture workflow, and acceptance criteria. Run `powershell -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\Check-Windows.ps1` from the repository root for a non-destructive dependency report.

The full native RTX 3050 reconstruction and room accuracy have **not yet** been verified; CI checks do not substitute for this laptop test.

## Run for development (Windows PowerShell)

Prerequisites: Node.js 22+, Python 3.12+, npm, Git.

**1) API — terminal A**

```powershell
cd apps/api
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs. API automatically creates `space_sync.sqlite3` and `uploads/` in its working directory.

**2) Web — terminal B**

```powershell
cd apps/web
npm install
npm run dev
```

Open http://localhost:3000. If the API is not on your machine, set `NEXT_PUBLIC_API_URL` to the API base URL before starting the web app.

## Phase 4: COLMAP / RTX 3050 configuration

The Phase 4 worker is local and requires a separately installed **COLMAP CLI** with appropriate CUDA support for GPU acceleration. Install from the official COLMAP project at https://colmap.github.io/ or its official releases. Ensure the `colmap` executable is on PATH or set `SPACE_SYNC_COLMAP_BIN` to its exact executable path before starting FastAPI. If the binary is a Windows batch launcher, use its exact path.

Verify availability with `colmap --help` and `GET /sfm/capabilities`. In Room Capture, upload at least 3 images (10–25 with 60–80% overlap recommended), and choose **Start sparse reconstruction**. Use GPU acceleration when a CUDA-compatible COLMAP build is installed. If COLMAP lacks GPU support, uncheck GPU acceleration; the backend selects compatible CPU flags based on the installed COLMAP version.

The worker performs:
1. Copy Phase 3 processed frames into an isolated input folder.
2. Run OpenCV ORB adjacent-frame match diagnostics (supplementary; COLMAP uses SIFT).
3. Run COLMAP `feature_extractor` → `exhaustive_matcher` → `mapper`.
4. Select the largest disconnected sparse model by registered-image file size.
5. Export selected model to COLMAP text and parse camera intrinsics, world-to-camera poses, camera centers and colored sparse points. Also inspect COLMAP verified two-view geometries for SIFT match statistics.
6. Display up to 18,000 randomly sampled colored points and camera markers in the browser. Export the full sparse point cloud as ASCII PLY and the COLMAP text model ZIP.

The coordinate system has **arbitrary orientation and scale**, so the sparse cloud cannot be used as accurate room measurements. A texture/mesh is not yet produced. The in-process worker handles one job at a time, and a server restart interrupts running jobs. For production, a durable queue, authentication and private storage are required.

### Automated validation versus native validation

CI tests pose math, text-model parsing, simulated COLMAP steps, Phase 5 command orchestration and API job persistence, asset serving, error paths, and browser typechecks. **CI does not install or run COLMAP, CUDA, Open3D meshing or real room reconstructions**. The first real-hardware validation with an RTX 3050 belongs at the Phase 4/5 integration checkpoint.

## Phase 5: dense reconstruction, RTX 3050

Phase 5 extends Phase 4. It reuses the exact COLMAP sparse model selected during camera-pose estimation; it does not restart SfM or substitute generated room geometry.

Install optional CPU-side meshing packages inside the API virtual environment:

```powershell
pip install -r requirements-dense.txt
```

COLMAP itself is a **separately installed CUDA-enabled executable** (https://colmap.github.io/). Use an RTX 3050 with current compatible NVIDIA drivers; check `nvidia-smi` and `colmap patch_match_stereo --help`. COLMAP's GPU-based PatchMatch stereo is required for Phase 5; the CPU fallback for Phase 4 feature extraction does not extend to COLMAP dense reconstruction.

In Room Capture:

Before a real room test, the optional native smoke test can verify your Open3D installation with synthetic geometry:

```powershell
$env:SPACE_SYNC_RUN_NATIVE_TESTS = "1"
python -m pytest tests/test_dense_native.py -q
```

This does not run COLMAP or measure real-room accuracy.

1. Upload at least 8–25 sharp, overlapping photos of a room (or a slow video).
2. Run Phase 4 **Start sparse reconstruction** until camera poses and sparse points appear.
3. Run Phase 5 **Generate 3D mesh**. Default `low_vram` is tuned conservatively for RTX 3050 laptops with 4 GB VRAM. Try `balanced` only if GPU/CPU memory permits.
4. Review extracted depth-map count, fused point count, triangle count, and view the generated mesh in the capture screen.
5. Select **Open in 3D Studio** to inspect the GLB model in the editor workspace. Use the download links for the full dense point cloud (`.ply`), clean mesh (`.ply`), or Three.js-ready colored mesh (`.glb`).

| Quality | Max depth image side | PatchMatch consistency | Open3D Poisson depth |
|---|---:|---|---:|
| low_vram (default) | 768 px | photometric | 7 |
| balanced | 1024 px | geometric | 8 |
| detailed | 1400 px | geometric | 9 |

The worker runs: `image_undistorter` → `patch_match_stereo` → `stereo_fusion` → Open3D point filtering, Poisson surface reconstruction, density trimming and triangle simplification → GLB export using trimesh.

**Important engineering limitations:**
- COLMAP depth/mesh output is **relative**, not calibrated physical room dimensions. The browser normalizes the imported geometry for viewing only.
- Poisson may close holes or create artificial surfaces in empty regions; this mesh is not necessarily watertight, clean, or faithful for every room.
- The GLB uses per-vertex colors inferred from fused observations, **not a photorealistic texture atlas**.
- COLMAP CUDA must be installed separately, may be sensitive to GPU VRAM, and is not exercised in CI. Real photos are essential for end-to-end quality checks.
- Open3D Poisson runs on CPU and uses system RAM. COLMAP dense reconstruction still needs CUDA.
- Jobs run in a single API process's bounded worker. A process restart interrupts running work and may leave stale `queued` or `running` rows. Persistent production workers, cancellation, and restart recovery are Phase 9 tasks.
- The frontend does **not yet allow moving furniture directly onto reconstructed walls/floors**. Editable semantic room surfaces are Phase 6.

### Phase 5 API

| Method | Route | Purpose |
|---|---|---|
| GET | `/dense/capabilities` | Detect local COLMAP / Open3D dependencies |
| POST | `/reconstructions/{sparse_id}/dense?quality=low_vram` | Queue dense GPU reconstruction |
| GET | `/reconstructions/{sparse_id}/dense` | Latest dense job |
| GET | `/dense/{dense_id}` | Job stage, progress and metrics |
| GET | `/dense/{dense_id}/metrics` | Mesh and depth-map statistics |
| GET | `/dense/{dense_id}/point-cloud.ply` | Full fused cloud |
| GET | `/dense/{dense_id}/mesh.ply` | Cleaned triangle mesh |
| GET | `/dense/{dense_id}/mesh.glb` | Browser-ready GLB |

## Phase 6: room understanding and editable geometry

Full phase guide: [docs/phase-6-room-understanding.md](docs/phase-6-room-understanding.md).

After finishing Phase 5 in **Room Capture**, select **Analyze surfaces**. The worker detects candidate geometric planes from the actual fused dense cloud using Open3D RANSAC. Select the true floor, click two points on the reconstructed 3D model with a **known straight-line physical separation**, enter the measurement in meters, and choose **Estimate editable room dimensions**. Review or correct the proposed width, length and height, then select **Confirm and open editable room**.

The editable room uses the existing parametric editor, while the captured GLB can be toggled as a translucent, floor-aligned reference. Changes save in browser storage; use **Save to database** to persist the room and its reconstruction/calibration provenance in SQLite.

**Important:** The first plane is only a candidate, not automatically the floor. Camera axes, absolute scale and the up direction are ambiguous in uncalibrated SfM. The user must select the floor and calibrate a physical distance, and may flip the suggested up direction. Incomplete or occluded surfaces can result in incorrect walls or dimensions. The editor assumes a rectangular footprint; polygonal walls, real door/window openings and furniture placement directly on nonplanar mesh surfaces remain outside Phase 6.

Phase 6 needs the optional Open3D dependencies already installed for Phase 5. No paid AI API is used. The analysis job is saved to the existing local SQLite DB, with a single in-process execution worker. CUDA reconstruction and real room tests remain pending.

For an optional native Open3D synthetic-room segmentation smoke test on your laptop:

\`\`\`powershell
$env:SPACE_SYNC_RUN_NATIVE_TESTS = "1"
python -m pytest tests/test_room_understanding_native.py -q
\`\`\`

Phase 6 API:

| Method | Route | Purpose |
|---|---|---|
| POST | \`/dense/{dense_id}/analyze\` | Queue Open3D plane candidate analysis |
| GET | \`/dense/{dense_id}/analysis\` | Plane job status and progress |
| GET | \`/dense/{dense_id}/planes\` | Candidate planes and support geometry |
| POST | \`/dense/{dense_id}/layout-proposal\` | Metric room estimate from user-selected floor and reference |

## Automated tests

```powershell
# From apps/api (inside activated virtualenv)
pytest -q

# From apps/web
npm run test
npm run lint
npm run build
```

GitHub Actions runs backend tests, frontend geometry tests, TypeScript checking and a Next.js build.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| POST / GET | `/rooms` | Create/list saved rooms |
| GET / PUT / DELETE | `/rooms/{uuid}` | Read/update/delete a room |
| POST / GET | `/captures` | Upload/process or list captures |
| GET / DELETE | `/captures/{uuid}` | Inspect or delete capture |
| GET | `/captures/{uuid}/frames/{filename}` | Frame preview |
| GET | `/sfm/capabilities` | Check local COLMAP availability |
| POST | `/captures/{uuid}/reconstruct?use_gpu=true` | Queue a sparse reconstruction |
| GET | `/captures/{uuid}/reconstruction` | Latest reconstruction job |
| GET | `/reconstructions/{job_uuid}` | Job status and progress |
| GET | `/reconstructions/{job_uuid}/result` | Reconstruction metrics and camera poses |
| GET | `/reconstructions/{job_uuid}/cloud` | Sampled sparse colored point cloud |
| GET | `/reconstructions/{job_uuid}/export` | Download COLMAP model ZIP |
| GET | `/reconstructions/{job_uuid}/ply` | Download full sparse point cloud in PLY format |

Uploads: JPG, JPEG, PNG, WebP (15 MB per image), MP4/MOV/WebM (150 MB per video), max 160 MB total. Videos must be <=10 minutes and supported by the OpenCV codec build. Frames must be >=240 px on the shorter dimension. Gallery previews are downscaled to <=960 px; COLMAP input frames retain up to 2560 px from new uploads.

**Known limitations:** OpenCV video decoding depends on installed codecs; MOV and WebM support varies across platforms. Large files are processed synchronously in this MVP, so the API may respond slowly. Blur/brightness warnings are heuristics, not scientifically calibrated quality scores. Data lacks accounts/authentication; bind the local API only to loopback. Before public deployment, add background workers, authentication, quotas, secure private object storage, and rate limiting.

## Engineering roadmap

- [x] Phase 1 — project foundation, API and CI.
- [x] Phase 2 — functional manual 3D editor and local persistence.
- [x] Phase 3 — photo/video ingestion and preprocessing.
- [x] Phase 4 — sparse SfM pipeline, camera pose estimation, job API and viewer (code integrated; native GPU acceptance test pending).
- [x] Phase 5 — dense stereo fusion, Open3D meshing, GLB import/viewing (code integrated; real CUDA acceptance test pending).
- [x] Phase 6 — plane candidates, user-calibrated rectangular room proposals, editable studio and aligned scan reference (code integrated; real-room acceptance test pending).
- [ ] Phase 7 — realistic furniture assets and advanced design tools.
- [ ] Phase 8 — local AI-assisted layout suggestions and optimization.
- [ ] Phase 9 — optimized background processing and robustness.
- [ ] Phase 10 — deployment, benchmarks and demo.

Hardware confirmed in first laptop test: RTX 3050 Laptop GPU with 6 GB VRAM. CUDA model inference remains dependent on the installed PyTorch build.
