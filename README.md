# Space Sync

**Space Sync** is a local-first interactive room editor and photo/video capture preprocessing prototype. It is designed to grow into an AI-powered 3D reconstruction and interior design platform.

## Status — phases 1–3

- Phase 1: Next.js/TypeScript frontend, FastAPI + SQLite backend, CI and unit tests.
- Phase 2: React Three Fiber editor, parametric walls and floor, five placeholder furniture shapes, move/rotate gizmos, 25 cm translation snap, 15 degree rotation snap, collision and room-boundary validation, undo/redo, local auto-save, JSON import/export and optional explicit backend sync.
- Phase 3: upload 1–30 overlapping photos **or** one video; validate extensions and file signatures; bound upload sizes; save originals locally; extract up to 24 frames, downscale previews; compute blur and brightness checks; view capture gallery and delete local captures.
- **Not implemented:** camera pose estimation, Structure from Motion, true depth estimation, 3D mesh generation, semantic room parsing, realistic furniture asset library, authentication, hosted deployment.

The editor starts with manual room dimensions. **Uploaded captures do not generate 3D rooms yet.** Room persistence uses SQLite, whereas images/videos are stored in a local folder. There is no external paid AI service.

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

Uploads: JPG, JPEG, PNG, WebP (15 MB per image), MP4/MOV/WebM (150 MB per video), max 160 MB total. Videos must be <=10 minutes and supported by the OpenCV codec build. Frames must be >=240 px on the shorter dimension. Preview frames are downscaled to <=1280 px.

**Known limitations:** OpenCV video decoding depends on installed codecs; MOV and WebM support varies across platforms. Large files are processed synchronously in this MVP, so the API may respond slowly. Blur/brightness warnings are heuristics, not scientifically calibrated quality scores. Data lacks accounts/authentication; bind the local API only to loopback. Before public deployment, add background workers, authentication, quotas, secure private object storage, and rate limiting.

## Engineering roadmap

- [x] Phase 1 — project foundation, API and CI.
- [x] Phase 2 — functional manual 3D editor and local persistence.
- [x] Phase 3 — photo/video ingestion and preprocessing.
- [ ] Phase 4 — camera intrinsic/pose estimation with COLMAP.
- [ ] Phase 5 — dense 3D point cloud and mesh reconstruction.
- [ ] Phase 6 — semantic room geometry and editable surfaces.
- [ ] Phase 7 — realistic furniture assets and advanced design tools.
- [ ] Phase 8 — local AI-assisted layout suggestions and optimization.
- [ ] Phase 9 — optimized background processing and robustness.
- [ ] Phase 10 — deployment, benchmarks and demo.

Hardware target for upcoming CV processing: RTX 3050; VRAM capacity must be confirmed before choosing default depth model.
