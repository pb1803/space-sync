# Space Sync — First RTX 3050 Laptop Test

This checklist tests the real **Phase 3 → Phase 4 → Phase 5 → Phase 6** pipeline on Windows. GitHub CI passed simulated and mathematical tests, **not real CUDA or geometry-quality acceptance**. Your own room is the next source of evidence.

## What you need

- Windows laptop with an NVIDIA RTX 3050 (4, 6, or 8 GB VRAM; detect the actual value).
- Python **3.12** (64-bit), Node.js **22+**, Git, stable internet for initial dependencies.
- An official **CUDA-enabled COLMAP Windows build**, downloaded from https://github.com/colmap/colmap/releases . The CUDA build matters: the non-CUDA Windows package cannot run our GPU PatchMatch stage.
- Phone camera, **12–25 sharp, overlapping photographs** of a rectangular room (or a slow walkthrough video), and a tape measure for one known 1–3 meter straight-line distance.
- Free disk space for dependencies plus reconstructed imagery. Native libraries and intermediate depth maps can consume substantial storage.

### 0. Get or update your repository

Choose **one** command sequence:

```powershell
git clone https://github.com/pb1803/space-sync.git
cd space-sync
```

Or in an existing clone, run `git pull origin main`.

### 1. NVIDIA / COLMAP

In PowerShell:

```powershell
nvidia-smi
```

Read the **dedicated GPU memory** and driver version. Do not guess the VRAM tier based on the RTX 3050 name.

From the official COLMAP releases page, download the Windows CUDA ZIP (for example, the official 4.2.1 asset `colmap-x64-windows-cuda.zip`). Extract it to a directory such as `C:\Tools\COLMAP`. Find the actual `COLMAP.bat`:

```powershell
Get-ChildItem C:\Tools\COLMAP -Recurse -Filter COLMAP.bat
```

In the **API terminal**, set the path displayed by that command (the path below is just an example):

```powershell
$env:SPACE_SYNC_COLMAP_BIN = 'C:\Tools\COLMAP\COLMAP.bat'
& $env:SPACE_SYNC_COLMAP_BIN help
& $env:SPACE_SYNC_COLMAP_BIN patch_match_stereo --help
```

The first command should list COLMAP commands. The second should show PatchMatch options. Our program probes the executable's flags before executing them. If the CUDA-enabled build does not run with your driver, send the exact error instead of trying random installers.

You do not normally need to install the entire CUDA Toolkit separately to run an official prebuilt COLMAP CUDA package, but a compatible NVIDIA driver is necessary. Building COLMAP from source is a different workflow.

### 2. Install API dependencies — PowerShell terminal A

Run these from the repo root. Keep the `SPACE_SYNC_COLMAP_BIN` environment variable in this terminal.

```powershell
cd apps\api
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dense.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

This installs Open3D and trimesh as well as FastAPI/OpenCV. The **first three phases work without COLMAP**, but Phase 4/5 requires COLMAP and Stage 5 needs the optional dense packages.

If PowerShell cannot find `py -3.12`, install Python 3.12 x64 from python.org and retry; do not automatically substitute another Python version.

Verify in a third terminal after API starts:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/sfm/capabilities
Invoke-RestMethod http://127.0.0.1:8000/dense/capabilities
```

Expected: `colmap_installed: true` and `mesh_dependencies_installed: true`. **This does not prove CUDA works** — CUDA will only be tested when COLMAP processes images.

### 3. Install and start the web app — terminal B

From repo root:

```powershell
cd apps\web
npm install
npm run test
npm run lint
npm run dev
```

Open **http://localhost:3000**. It connects to `http://127.0.0.1:8000` by default.

For a non-destructive setup report, run from repo root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Check-Windows.ps1
```

### 4. Capture and reconstruct your actual room

Take 12–25 photographs around a **simple rectangular room**. Move slowly, overlap adjacent views, keep floor–wall edges in frame, avoid major motion blur, mirrors and strong reflections. Take a tape measurement between two easy-to-identify points in the room (preferably 1–3 meters apart).

Within Space Sync:

1. Open **Room Capture** → select photos → **Analyze room capture**. Check the extracted preview gallery for blur/brightness warnings.
2. In Phase 4 choose **Use GPU acceleration** → **Start sparse reconstruction**. Check registered cameras and sparse cloud; if only 2–3 cameras register, use better overlapping photos.
3. In Phase 5 choose **RTX 3050 · Low VRAM (768px)** → **Generate 3D mesh**. Inspect dense depth-map count, fused points and reconstructed mesh. Download the GLB to retain evidence.
4. In Phase 6 select **Analyze surfaces**. Select the **actual floor** among the candidate planes; do not assume the largest plane is automatically the floor.
5. Click two points on the 3D mesh with a **known real-world distance**. Enter that measured distance in meters. Click **Estimate editable room dimensions**.
6. Compare estimated width/length/height with your actual room; correct any estimates before confirming.
7. Click **Confirm and open editable room**, toggle **Show scan overlay**, place a sofa/chair, and save the room to the local database. Reload it to verify persistence.

The saved model overlays an editable rectangular room, but the actual GLB triangle mesh is still a view-only reference. This is intentional for Phase 6.

### 5. What constitutes a successful first test?

Record the result of each stage rather than merely checking that the webpage loads.

| Stage | Minimum useful evidence |
|---|---|
| Environment | RTX 3050/VRAM, COLMAP capabilities, Open3D import |
| Ingestion | Number of preview frames and quality warnings |
| Sparse SfM | Registered images / total, sparse points, any errors |
| Dense | Depth maps, fused point count, GLB loaded in viewport |
| Room understanding | Candidate plane outlines, chosen floor, reference distance |
| Calibration | Estimated vs measured width/length/height in meters |
| Editor | Scanned room shown, furniture movable, saved/reloaded |

Measure dimension errors in meters and percent: `abs(estimated - measured)` and `100 * abs(estimated-measured)/measured`. **Never claim accuracy from simulated or synthetic CI tests.**

### 6. If anything fails

Send the terminal error message plus which of these stages failed (environment, upload, sparse, dense, analysis, editor). Also include a screenshot of the browser error panel if present. Avoid uploading personal room photos unless you're comfortable sharing them.

On 4 GB RTX 3050, use **Low VRAM** first; if COLMAP still runs out of memory, lower input resolution / reduce image count and report the precise GPU error. Open3D Poisson meshing primarily uses system RAM and may run out independently of GPU VRAM.
