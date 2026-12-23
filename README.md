# Space Sync

**Local-first 3D room planning with experimental photo-to-room reconstruction.**

Space Sync combines a practical, editable 3D room studio with a computer-vision research pipeline for recovering visible room surfaces from photos or a video walkthrough. The goal is to help people test furniture arrangements against a scan of their actual space—without sending private room images to a paid cloud inference API.

> **MVP status:** The manual 3D editor, capture workflow and local saving are implemented and automatically tested. **Automatic accurate full-room reconstruction is experimental and has not passed real-room acceptance testing.** A partially reconstructed mesh is not a usable room.

**Repository:** https://github.com/pb1803/space-sync  
**Demo:** Local Windows development; no verified public GPU-hosted application.

## Contents

- [Project preview](#project-preview)
- [What works today](#what-works-today)
- [Architecture](#architecture)
- [Verified evaluations](#verified-evaluations)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Repository layout](#repository-layout)
- [Current limitations](#current-limitations)
- [Attribution and licensing](#attribution-and-licensing)

## Project preview

**Primary live demonstration:** run locally and open `http://localhost:3000`. The app has two tabs:

| 3D Room Studio | Room Capture |
| --- | --- |
| Set dimensions; add, select, rotate, drag and remove furniture; reject collisions; undo/redo; save locally, as JSON or to SQLite. | Upload photos or video; inspect frames and overlap; optionally run COLMAP, Depth Anything V2 (single view) or Depth Anything 3 Small/Base; review reconstructed geometry. |

Screenshots from the real working application will be added **after capture from a verified local run**. No fabricated UI renders, stock screenshots or fake demo URLs are included.

## What works today

| Component | Implementation | Confidence |
| --- | --- | --- |
| Interactive editor | Three.js / React Three Fiber, floor/walls, five simplified furniture shapes, transform gizmos, snapping, bounding-box/collision validation, history | Tested by automated geometry tests and frontend build |
| Persistence | Browser autosave and JSON import/export, local SQLite API room create/update/read/delete | Tested in API integration tests |
| Capture | Local uploads, file-signature/size validation, OpenCV frame extraction, blur/exposure checks, video support | Tested in mocked/in-process API checks |
| Capture geometry quality | ORB fundamental-matrix verified overlap groups, sparse registration warnings, dense fragmentation indicators | Deterministic tests; overlap is heuristic |
| COLMAP sparse / dense | Local CLI SIFT + SfM, PatchMatch GPU stereo, fusion, Open3D Poisson meshing, PLY/GLB | Endpoints implemented; real-room result previously **failed visual acceptance** |
| Depth Anything V2 | One-photo relative-depth, photo-textured **2.5D** visualization | Optional pretrained weights, real native test pending |
| Depth Anything 3 | Small/Base local inference adapter, predicted camera poses/depth, observed-surface GLB + PLY; max six views in a jointly aligned batch | CPU mathematics/API tests passed; real GPU inference/quality unverified |
| Structured room proposal | Geometric plane candidates → user selects floor → measures a reference → reviews a rectangular room → editor overlay | User-guided; **not automatic semantic floorplan extraction** |
| Local processing jobs | SQLite job metadata, one in-process GPU worker, interrupted-job recovery on API restart | Test coverage for job lifecycle and restart |

### Product boundaries

- One photograph shows only one viewpoint. Depth estimates can create a *plausible visible surface*, not the unseen sides of a room.
- Neural models are **pretrained third-party models**; Space Sync does not claim to have trained DA3.
- Neural Small/Base currently processes **1–6 views** jointly; 12–30 photos are **not globally stitched**.
- Users must confirm the floor and supply one physical measurement; walls and furniture are not autonomously recognized and converted to independent editable meshes.
- No third-party service receives your room images during local inference. Initial pretrained model download and dependency installation do use the internet.

## Architecture

```mermaid
flowchart TD
    A["Room photographs or video"] --> B["FastAPI + local capture storage"]
    B --> C["OpenCV frames + overlap diagnostics"]
    C --> D["COLMAP sparse / dense (optional)"]
    C --> E["Depth Anything 3 Small/Base (experimental)"]
    C --> F["Depth Anything V2 one-photo 2.5D (experimental)"]
    D --> G["Observed geometry: PLY / GLB"]
    E --> G
    G --> H["Open3D plane candidates"]
    H --> I["User confirms floor and measures distance"]
    I --> J["Parametric, editable rectangular room"]
    J --> K["Three.js Room Studio + scan overlay"]
    K --> L["Local browser autosave / SQLite / JSON"]
    B --> M["SQLite job metadata"]
```

- **Frontend:** Next.js, React, TypeScript, Three.js, React Three Fiber, Drei.
- **Backend:** Python 3.12, FastAPI, Pydantic, SQLite, OpenCV, Open3D, trimesh.
- **Geometry:** COLMAP SfM/MVS, relative-depth backprojection, world-to-camera matrix transforms, geometric plane RANSAC and physically supplied scale.
- **AI:** PyTorch and the official pretrained Depth Anything checkpoints (optional).
- **Concurrency:** one local in-process worker shared by GPU-heavy stages. Server restarts mark interrupted jobs failed; this is not a durable distributed queue.

Read [hybrid reconstruction engineering details](docs/hybrid-neural-pipeline.md) and [first laptop test procedure](docs/first-laptop-test.md). See the [MVP completion audit](docs/mvp-audit.md) and [resume/interview package](docs/resume-and-interview.md) for current verified scope and demo guidance.

## Verified evaluations

### Real-room baseline: observed **failure**, not a success claim

A user-run COLMAP reconstruction of **12 photographs** on an NVIDIA **RTX 3050 6 GB** laptop reported:

| Metric | Observed |
| --- | ---: |
| Views registered | **7 / 12** |
| Sparse points | **1,587** |
| Mean reprojection residual | **0.69 px** |
| Verified image pairs | **49** |
| Verified correspondences | **36,921** |
| End-to-end usable-room reconstruction | **Not achieved** |

A small reprojection residual is not proof of accurate room geometry when nearly half of the views are unregistered. Evidence provenance: [recorded baseline](evals/data/colmap_2026-12-23_user_capture.json). This dataset contains the user's reported local metrics—not committed private photographs.

### Automated checks

GitHub Actions on push/PR uses Python 3.12 and Node 22 to run backend pytest (including API contract tests), frontend Vitest, TypeScript type checks and Next.js production build. A green CI result verifies these checks **only**; CI does not run a trained Depth Anything checkpoint, COLMAP CUDA reconstruction, physically calibrated room measurement or visual accuracy evaluation.

[Review GitHub Actions](https://github.com/pb1803/space-sync/actions). Test counts and current status must be read from the corresponding run; do not infer them from badges.

### Reproducible Small/Base benchmark

The evaluation scripts record **actual** image counts, compute times, PyTorch CUDA memory use, pose shapes and failures. Results are intentionally **pending until executed on the 6 GB laptop**.

```powershell
cd apps/api
.\.venv\Scripts\python.exe scripts\benchmark_da3.py --images "uploads\<capture-id>" --models small --counts 1,2,4 --resolution 392 --out da3-benchmark
.\.venv\Scripts\python.exe scripts\benchmark_da3.py --images "uploads\<capture-id>" --models base --counts 1,2,4 --resolution 392 --out da3-base-benchmark
cd ../..
python evals/summarize_da3.py apps/api/da3-benchmark/results.json apps/api/da3-base-benchmark/results.json
```

Use the **same connected image sequence** and model input resolution for fair comparison. See [evaluation protocol](evals/README.md) and [model installation](docs/hybrid-neural-pipeline.md). Do not compare raw COLMAP sparse point count to neural point count as if they were accuracy scores.

## Quick start

**Windows 10/11; Python 3.12; Node.js 22+; Git.** Native dense COLMAP reconstruction requires the separately installed official Windows CUDA COLMAP package and a compatible NVIDIA driver.

```powershell
git clone https://github.com/pb1803/space-sync.git
cd space-sync
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Check-Windows.ps1
```

**Terminal A — local API:**

```powershell
cd apps\api
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# For 3D meshing: .\.venv\Scripts\python.exe -m pip install -r requirements-dense.txt
# COLMAP example; replace with the path to your real extracted launcher:
# $env:SPACE_SYNC_COLMAP_BIN = "D:\Downloads\colmap-x64-windows-cuda (1)\COLMAP.bat"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal B — web UI:**

```powershell
cd apps\web
npm install
npm run dev
```

Open **http://localhost:3000** (API documentation: **http://127.0.0.1:8000/docs**).

Configuration examples: [FastAPI variables](apps/api/.env.example) and [web variables](apps/web/.env.example). The Python API uses `SPACE_SYNC_DB`, `SPACE_SYNC_ASSETS`, `SPACE_SYNC_COLMAP_BIN`; the browser uses `NEXT_PUBLIC_API_URL`. Set variables in the process environment; `.env.example` is **not** automatically imported. With default settings, SQLite and uploads reside in the API working directory.

Optional neural model installation is described in [the DA3 guide](docs/hybrid-neural-pipeline.md). Installation and pretrained model downloads are **not** required for the manual editor MVP.

**Run tests:**

```powershell
# from apps/api
.\.venv\Scripts\python.exe -m pytest -q
# from apps/web
npm run test
npm run lint
npm run build
```

## Usage

1. Open **3D Room Studio**, set dimensions and use **Add furniture**. Move/rotate a selected object; verify that placements crossing the wall or another object are rejected.
2. Press **Ctrl+Z** to undo; use JSON export/import or **Save to database** and reload it. This is the reliable local-demo workflow.
3. Optionally open **Room Capture** and upload 1–30 images or one video. Check actual image overlap rather than only sharpness.
4. For experimental reconstruction, select the neural DA3 path (after installing the official model), or run legacy COLMAP. Review depth and geometry warnings rather than assuming the mesh is complete.
5. If enough room surfaces are recovered, select the actual floor, pick two points of known separation, enter their **measured meters**, and confirm the estimated room dimensions. A translucent scanned reference can be toggled in the editor.

## Repository layout

```text
apps/
  api/
    app/          FastAPI routes, capture, SfM, depth models, job processing, geometry
    scripts/      DA3 benchmark runner
    tests/        Unit, API integration, geometry and opt-in native tests
    requirements*.txt
  web/
    app/          Next.js routes and styles
    components/   3D editor, capture, sparse/dense/neural reconstruction
    lib/          Layout collision and coordinate transforms with tests
docs/            Capture guides, architecture and hardware procedures
evals/           Baseline evidence, benchmark analysis, evaluation protocol
scripts/         Windows setup checker
.github/workflows/ci.yml
```

## Current limitations

**Working demo:** local 3D planning, saved layouts, room capture UI and job orchestration. **Experimental:** real photo-derived room quality. The first real-room test produced an unrecognizable reconstruction; no fixed accuracy, runtime improvement or reliable complete-room scan is claimed.

Future research: DA3 Small/Base *measured* GPU benchmarking, global pose alignment across more than six views, semantic floor/wall/opening detection, object reconstruction, photorealistic appearance recovery, repeatable held-out room-dimension error evaluation and appropriate GPU deployment. Keep heavy native inference local until its hardware, cost and privacy requirements are independently verified.

## Attribution and licensing

This repository uses open-source libraries listed in its dependency files. **Depth Anything 3 Small/Base** are third-party ByteDance Seed pretrained models (their model cards specify Apache 2.0). COLMAP, Open3D, Three.js and other libraries retain their own licenses. Check the relevant upstream terms before redistributing models or including them commercially.

**Project-level license:** not specified; do not assume permission for third-party reuse until the maintainer chooses and adds an appropriate `LICENSE` file.
