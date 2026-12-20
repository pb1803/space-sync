# Space Sync

**Space Sync** is a local-first interactive room editor and photo/video capture preprocessing prototype. It is designed to grow into an AI-powered 3D reconstruction and interior design platform.

## Status — phases 1–4

- Phase 1: Next.js/TypeScript frontend, FastAPI + SQLite backend, CI and unit tests.
- Phase 2: React Three Fiber editor, parametric walls and floor, five placeholder furniture shapes, move/rotate gizmos, 25 cm translation snap, 15 degree rotation snap, collision and room-boundary validation, undo/redo, local auto-save, JSON import/export and optional explicit backend sync.
- Phase 3: upload 1–30 overlapping photos **or** one video; validate extensions and file signatures; bound upload sizes; save originals locally; extract up to 24 frames, downscale previews; compute blur and brightness checks; view capture gallery and delete local captures.
- Phase 4: COLMAP SIFT feature extraction and exhaustive matching, incremental Structure-from-Motion, registered camera poses, sparse 3D colored feature points, OpenCV adjacent-view diagnostics, SQLite-backed progress jobs, 3D sparse viewer, model ZIP export. Native COLMAP execution on the RTX 3050 still requires local hardware testing.
- **Not implemented:** dense depth estimation, complete mesh generation, semantic room parsing, accurate room measurements, realistic furniture asset library, authentication, hosted deployment.

The editor starts with manual room dimensions. Uploaded captures can produce a **sparse point cloud and camera poses** when COLMAP is installed, but cannot yet produce a complete editable 3D room mesh. Room persistence uses SQLite, whereas images/videos are stored in a local folder. There is no external paid AI service.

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

CI tests pose math, text-model parsing, simulated COLMAP steps, API error paths, job persistence and browser typechecks. **CI does not install or run COLMAP, CUDA or real room reconstructions**. The first real-hardware validation with an RTX 3050 belongs at the Phase 4/5 integration checkpoint.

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
- [ ] Phase 5 — dense 3D point cloud and mesh reconstruction.
- [ ] Phase 6 — semantic room geometry and editable surfaces.
- [ ] Phase 7 — realistic furniture assets and advanced design tools.
- [ ] Phase 8 — local AI-assisted layout suggestions and optimization.
- [ ] Phase 9 — optimized background processing and robustness.
- [ ] Phase 10 — deployment, benchmarks and demo.

Hardware target for upcoming CV processing: RTX 3050; VRAM capacity must be confirmed before choosing default depth model.
