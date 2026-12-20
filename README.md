# Space Sync

**Space Sync** is a local-first interactive room editor and photo/video capture preprocessing prototype. It is designed to grow into an AI-powered 3D reconstruction and interior design platform.

## Status — phases 1–5

- Phase 1: Next.js/TypeScript frontend, FastAPI + SQLite backend, CI and unit tests.
- Phase 2: React Three Fiber editor, parametric walls and floor, five placeholder furniture shapes, move/rotate gizmos, 25 cm translation snap, 15 degree rotation snap, collision and room-boundary validation, undo/redo, local auto-save, JSON import/export and optional explicit backend sync.
- Phase 3: upload 1–30 overlapping photos **or** one video; validate extensions and file signatures; bound upload sizes; save originals locally; extract up to 24 frames, downscale previews; compute blur and brightness checks; view capture gallery and delete local captures.
- Phase 4: COLMAP SIFT feature extraction and exhaustive matching, incremental Structure-from-Motion, registered camera poses, sparse 3D colored feature points, OpenCV adjacent-view diagnostics, SQLite-backed progress jobs, 3D sparse viewer, model ZIP export. Native COLMAP execution on the RTX 3050 still requires local hardware testing.
- Phase 5: dense multiview stereo and GPU depth maps, COLMAP stereo fusion, Open3D point cleanup and Poisson surface meshing, PLY and GLB export, persistent job progress, 3D mesh previews in Room Capture and the 3D Studio. **RTX 3050/real-room acceptance test is still pending**; CI uses mocked native tools.
- **Not implemented:** automatic editable room geometry, metric scale calibration, object-aware placement on reconstructed surfaces, photorealistic texture baking, realistic furniture asset library, authentication, hosted deployment.

The editor starts with manual room dimensions. Uploaded captures can produce a **sparse point cloud and camera poses** followed by **dense depth maps, a fused cloud, and a viewable mesh** when COLMAP CUDA and Open3D are installed. Generated surfaces are viewable but not yet an editable measured room. Room persistence uses SQLite, whereas images/videos are stored in a local folder. There is no external paid AI service.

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

Uploads: JPG, JPEG, PNG, WebP (15 MB per image), MP4/MOV/WebM (150 MB per video), max 160 MB total. Videos must be <=10 minutes and supported by the OpenCV codec build. Frames must be >=240 px on the shorter dimension. Preview frames are downscaled to <=1280 px.

**Known limitations:** OpenCV video decoding depends on installed codecs; MOV and WebM support varies across platforms. Large files are processed synchronously in this MVP, so the API may respond slowly. Blur/brightness warnings are heuristics, not scientifically calibrated quality scores. Data lacks accounts/authentication; bind the local API only to loopback. Before public deployment, add background workers, authentication, quotas, secure private object storage, and rate limiting.

## Engineering roadmap

- [x] Phase 1 — project foundation, API and CI.
- [x] Phase 2 — functional manual 3D editor and local persistence.
- [x] Phase 3 — photo/video ingestion and preprocessing.
- [x] Phase 4 — sparse SfM pipeline, camera pose estimation, job API and viewer (code integrated; native GPU acceptance test pending).
- [x] Phase 5 — dense stereo fusion, Open3D meshing, GLB import/viewing (code integrated; real CUDA acceptance test pending).
- [ ] Phase 6 — semantic room geometry and editable surfaces.
- [ ] Phase 7 — realistic furniture assets and advanced design tools.
- [ ] Phase 8 — local AI-assisted layout suggestions and optimization.
- [ ] Phase 9 — optimized background processing and robustness.
- [ ] Phase 10 — deployment, benchmarks and demo.

Hardware target for upcoming CV processing: RTX 3050; VRAM capacity must be confirmed before choosing default depth model.
