# Space Sync — Simple MVP Workflow

**Goal:** photos of one room → 3D preview → editable room → move furniture.

This is the primary application flow. Research features such as COLMAP, alternate checkpoints, point clouds and calibration are hidden behind **Advanced diagnostics** in the interface.

## What a visitor does

1. Start the local frontend and FastAPI server.
2. Open **Room Capture** (default home screen).
3. Upload **10–12 overlapping photos of the same room** from actual translated camera viewpoints. Keep consecutive views overlapping; avoid major viewpoint jumps, mirrors and glare.
4. Click **Generate 3D room**. The default model is pretrained **Depth Anything 3 Small** at 336px for the 6GB RTX 3050.
5. Observe the resulting **3D scanned-surface preview**, not just a point-cloud count.
6. Enter approximate width, length and height and click **Open 3D room studio**. The system chooses the largest detected candidate plane as an *estimated* floor and overlays the generated geometry on a parametric room. Check it is actually a floor.
7. Add and drag furniture, then save in the browser, JSON or local database.

If learned geometry or floor detection fails, the UI explains that the scan was not successful. A clearly labeled **manual room editor** fallback is available. It must **not** be presented as an automatic scan.

## Behind the Generate button

1. **DA3 Small** predicts local camera poses/depth in four-photo windows.
2. Adjacent windows share two photographs. Pixel-wise 3D observations on those repeated photos provide correspondences.
3. Robust Sim(3) estimates scale, rotation and translation between the windows; alignment failure stops the merge instead of hiding a bad scene.
4. The engine triangulates locally coherent depth surfaces from all twelve views and exports one viewable colored GLB and a point cloud. It **does not invent unobserved walls** as measured surfaces.
5. Open3D RANSAC finds planar candidates. The quick editor uses user-entered approximate dimensions; optional advanced calibration uses tape-measured references.
6. Per-batch SIFT reprojection of predicted 3D points onto the next photograph supplies a **geometric consistency metric in pixels**. This is not real-world reconstruction accuracy.

The number of photos is capped at **16** in this experimental pipeline. There is no global bundle adjustment across all batches; alignment may drift. If a room has disconnected photo coverage or difficult geometry, the system may still fail.

## Windows setup (once)

From repository root, after following the README Python 3.12 virtualenv/API setup:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Setup-Neural.ps1
```

The helper installs optional inference requirements into the project's Python environment, installs the official DA3 source beside the repository and checks that PyTorch can see the NVIDIA GPU. First use downloads pretrained model weights. **A CUDA-enabled COLMAP installation does not guarantee CUDA-enabled PyTorch**.

Restart FastAPI and Next.js after installing.

## Full real-model test — required before claiming resume-ready 3D scanning

From `apps/api`:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_room_model.py --photos "uploads\<capture-id>" --model small --resolution 336 --out room-evaluation
```

This makes the model process the **actual 10–12 room photos** on your laptop and generates:
- `room-evaluation/observed-surfaces.glb`: estimated observed geometry you must visually inspect.
- `room-evaluation/predicted-cloud.ply`: projected color point cloud.
- `room-evaluation/evaluation.json`: actual runtime, GPU VRAM, batch joining errors, cross-view photo reprojection and any failures.

Compare photographed walls, floor corners and furniture boundaries to the GLB. An empty, fragmented or wildly warped mesh **fails acceptance**, even if processing succeeded.

### Evidence already verified

- On the original 12 photographs, a previous COLMAP run registered **7/12** views and only **1,587** sparse points. The result was unusable.
- A subsequent local SIFT matcher identified **35 geometrically verified photo pairs**, all 12 images connected. That is matching evidence, **not 3D success**.
- Automated GitHub CI tests synthetic camera transforms, backend contracts and the frontend build. Native pretrained DA3 on the user's RTX 3050 **has not been run here** because this execution environment has CPU-only PyTorch and no model weights.

A public 12-photo room dataset can also be run with `--photos` once legitimately downloaded from a licensed source. Do not combine unrelated random room pictures: 3D reconstruction requires photographs of **one shared space**.

## Scope deliberately deferred

Automatic semantic doors/windows, realistic furniture recognition, photorealistic NeRF or 3D Gaussian Splatting, team collaboration, hosted CUDA inference, irregular wall polygons and perfect reconstruction of hidden surfaces. None is required for the simple editor MVP; reliable actual room scanning is still the primary open quality milestone.
