# Space Sync — Hybrid Neural Reconstruction (Stages A–D)

## Engineering contract

1. **A — Benchmark:** Compare official DA3 Small/Base on the *actual* room photos, recording image count, inference time, peak CUDA memory, valid depths and pose shapes. Do not claim results that were not measured on the user's RTX 3050.
2. **B — Neural observed scene:** Predict depth and camera poses jointly for 1–6 geometrically connected photos. Project the observations to world XYZ and create a colored GLB containing triangulated *observed* patches and a binary PLY point cloud. We deliberately do not Poisson-fill hidden regions.
3. **C — Structured room proposal:** Run Open3D RANSAC on the neural cloud; ask the user to confirm a floor plane, click two points with a tape-measured separation and review width, length, height. No inference is automatically treated as an accurate measured room.
4. **D — Editable 3D studio:** The confirmed rectangular parametric room can be edited and saved with its source model provenance and an optional aligned scan overlay. Furniture uses editor coordinates; hidden surfaces are not claimed to have been reconstructed.

The first code integration is complete, but real DA3 weight loading, GPU memory, room accuracy and texture quality on the target RTX 3050 6 GB have **not yet been validated**. Code correctness and model usefulness are separate milestones.

## Official model and documentation

- Model Small: https://huggingface.co/depth-anything/DA3-SMALL (Apache 2.0).
- Model Base: https://huggingface.co/depth-anything/DA3-BASE (Apache 2.0).
- Official source: https://github.com/ByteDance-Seed/Depth-Anything-3
- Official Python API: https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/API.md

We use the official `DepthAnything3.from_pretrained(...).inference(image=[...], process_res=...)` API. The model returns depth `N×H×W`, camera intrinsics `N×3×3` and world-to-camera extrinsics `N×3×4`. **DA3's built-in GLB is a point-cloud visualization**; our new `neural_geometry.py` separately creates connected local surface patches from pixel neighborhoods with depth-edge and confidence filtering.

On a 6 GB GPU, joint multi-view attention may still exceed available VRAM at high resolutions or six images. The implementation **limits interactive batches to six views and defaults to Small / 392px / four connected views**. CPU inference is possible if the official package supports it but will be slower. Independent batches cannot be concatenated without proper global camera alignment; that larger-room stitching problem remains open.

## Installation — Windows PowerShell / Python 3.12

Start in your repository, with the working backend `.venv`:

```powershell
cd E:\resume\space-sync\space-sync\apps\api
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
```

Clone the official model source **outside** the Space Sync repository:

```powershell
cd E:\resume\space-sync
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git depth-anything-3

cd E:\resume\space-sync\space-sync\apps\api
.\.venv\Scripts\python.exe -m pip install -e "E:\resume\space-sync\depth-anything-3"
```

The upstream package's optional optimization dependencies vary by Windows/CUDA/PyTorch version. The official repository is the source of truth; do not install unverified CUDA wheels blindly.

Check GPU availability and package import:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -c "from depth_anything_3.api import DepthAnything3; print('DA3 import OK')"
```

If PyTorch reports `False`, use the official selector at https://pytorch.org/get-started/locally/ to install a compatible CUDA-enabled PyTorch build. A working COLMAP CUDA installation does **not** guarantee that PyTorch has CUDA enabled.

### Stage A — Actual Small/Base benchmark

Reuse the already-uploaded 12-photo capture in your local `apps/api/uploads` directory. The following is the previous example capture ID; adjust if your local ID differs:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_da3.py --images "uploads\3af7044c-fca1-43f2-b4a1-e1a931061aee" --models small --indices 0,4,5,7 --counts 1,2,4 --resolution 392 --export-glb --out da3-benchmark
```

This benchmarks one geographically connected set rather than the first four arbitrary photos. The script writes:
- `da3-benchmark/results.json`: observed inference success/failure, times, depth shapes, predicted pose shapes, CUDA peak allocated and reserved memory.
- `da3-benchmark/small-1views-depth.jpg`, `...2views...`, `...4views...`: depth previews to compare with the actual sofa/wall/floor boundaries. With `--export-glb`, official DA3 point-cloud GLBs are also exported for visual comparison (they are *not* architectural meshes).

Only after Small fits, compare Base on the exact same views:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_da3.py --images "uploads\3af7044c-fca1-43f2-b4a1-e1a931061aee" --models base --indices 0,4,5,7 --counts 1,2,4 --resolution 392 --export-glb --out da3-base-benchmark
```

**No performance/accuracy figures are prefilled.** These measurements must come from running the pretrained models on your laptop. Compare depth structure and estimated relative camera poses visually; runtime alone doesn't establish quality.

### Stage B/C/D — Through the app

Restart FastAPI and Next.js after installing dependencies, then open **Room Capture**. The new **Hybrid Engine / DA3 Neural Geometry** section appears before the earlier single-photo and COLMAP stages.

1. Select the photo frames from one visually connected group (the UI suggests one from the overlap report).
2. Start with **Small · 392px · four photos**. If CUDA OOM occurs, use **Small · 336px · one or two photos**.
3. Review the observed geometry, peak memory, and coordinate scale warning.
4. Choose **Analyze surfaces**, then select the actual floor candidate.
5. Click two known points on the observed surface, enter their tape-measured distance and review/correct dimensions.
6. Confirm the editable rectangular room. In 3D Studio, toggle the translucent scan overlay and place furniture.

If the candidate floor analysis fails, **do not manufacture a floor result**. This means the observed depth surfaces are insufficient or inconsistent; it requires improved input coverage, model comparison or a guided fallback.

The original COLMAP pipeline remains untouched as a reference baseline. The official DA3 model is pretrained by ByteDance, not trained by Space Sync. Our engineering contribution is integration, coordinate reconstruction, geometry filtering, scene understanding, calibration, persistence, and comparative tests.

## Remaining research milestones

- Benchmark on the **RTX 3050 6 GB** and compare the number of views against VRAM, reconstruction consistency and qualitative room geometry.
- Robust **global registration** across overlapping DA3 batches to support all 12–30 images, with loop closure / bundle adjustment or correspondence-based alignment. Current batches are *not* stitched.
- Semantic wall/floor/door segmentation and connected Manhattan/polygonal room layouts. Existing plane finding is user-guided RANSAC, not a trained semantic segmenter.
- Furniture object detection, independent 3D object assets, occlusion-aware meshes, texture optimization, photorealistic splats, and quantitative floorplan benchmarks.
- Recover from interrupted local jobs and enforce resource budgets across different model workers.

## Endpoint map

| API | Purpose |
|---|---|
| `GET /neural/capabilities` | Check DA3 Python package presence |
| `POST /captures/{id}/neural?model=small&resolution=392&indices=0,4,5,7` | Queue one local, joint-pose DA3 batch |
| `GET /captures/{id}/neural` | Latest job |
| `GET /neural/{job_id}` | Job progress and measured metrics |
| `GET /neural/{job_id}/mesh.glb` | Colored observed surfaces |
| `GET /neural/{job_id}/point-cloud.ply` | Real predicted point observations |
| `POST /neural/{job_id}/analyze` | Queue plane candidates |
| `GET /neural/{job_id}/analysis` | Plane analysis progress |
| `GET /neural/{job_id}/planes` | Planar candidate geometry |
| `POST /neural/{job_id}/layout-proposal` | User-calibrated editable room estimate |
