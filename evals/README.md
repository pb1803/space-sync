# Space Sync evaluation protocol

This directory separates **observed real-room failures**, **automated unit and simulated integration tests**, and **GPU/model performance pending native measurement**. These categories must never be merged.

## 1. Real-room COLMAP baseline — observed on the user's Windows laptop

[Raw user-reported run](data/colmap_2026-12-23_user_capture.json): 12 photos; 7 registered; 1,587 sparse points; mean reprojection error 0.69 px, 49 geometrically verified image pairs, 36,921 verified correspondences, 123,614 extracted SIFT features. User described the reconstructed room as unrecognizable. This is **evidence of a failed usable-room acceptance test**; a low reprojection error in a small registered subset is not evidence of full coverage.

Input photographs are not committed to GitHub because they depict a private residential interior. A comparable data set requires consent and a controlled recapture, with explicit documentation of capture viewpoint and lighting.

## 2. Unit + mocked API integration checks

```powershell
cd apps/api
.\.venv\Scripts\python.exe -m pytest -q
cd ../web
npm run test
npm run lint
npm run build
```

CI runs Python 3.12 and Node 22; tests exercise generated geometry, pose transforms, calibration, REST job lifecycle, invalid inputs and browser-side layout functions. Several native tests require optional dependencies and are skipped in standard CI. CI **does not load DA3 pretrained checkpoints, run CUDA COLMAP, or compare reconstructed 3D to ground truth**.

## 3. DA3 Small versus Base — pending native GPU benchmark

Official model code: https://github.com/ByteDance-Seed/Depth-Anything-3

Run the [hybrid neural pipeline](../docs/hybrid-neural-pipeline.md) benchmark with the *same* selected views, resolution, driver, PyTorch/CUDA and warmed/cold cache policy for both model variants.

```powershell
cd apps/api
.\.venv\Scripts\python.exe scripts\benchmark_da3.py --images "uploads\3af7044c-fca1-43f2-b4a1-e1a931061aee" --indices 0,4,5,7 --models small --counts 1,2,4 --resolution 392 --out da3-benchmark
.\.venv\Scripts\python.exe scripts\benchmark_da3.py --images "uploads\3af7044c-fca1-43f2-b4a1-e1a931061aee" --indices 0,4,5,7 --models base --counts 1,2,4 --resolution 392 --out da3-base-benchmark
cd ../..
python evals/summarize_da3.py apps/api/da3-benchmark/results.json apps/api/da3-base-benchmark/results.json --out evals/results/da3-summary.md
```

Verify the local capture ID and order before benchmarking. If the actual capture is in another directory, change the path. Run independent repeats for latency statistics rather than interpreting single-run values as stable percentiles. First-use model downloading, CUDA initialization and disk caching are major confounders.

**Measured fields:** wall-clock inference seconds, model import/load seconds, PyTorch reserved and allocated peak CUDA memory, successful output shapes, pose availability, and per-run error. These are **not reconstruction accuracy metrics**.

**Manual qualitative assessment:** visually inspect predicted depth boundaries for floor, wall corners, sofa and doorway, plus camera-pose consistency and GLB shape. Record failures and artifacts with actual screenshots; never fabricate screenshots.

## 4. End-to-end 3D acceptance test — not yet passed

Capture one deliberately simple, rectangular room with 20–30 well-overlapping photographs from translated camera locations. Hold out tape-measured floor width, length and ceiling height as ground truth. Run COLMAP and DA3 with the same source photos. Apply the same floor selection and calibration procedure.

Record:
- Registered views / input views (COLMAP), neural predicted poses (not directly comparable to COLMAP registration)
- Fused or projected observed points, spatial coverage of walls/floor (not just triangle count)
- Relative pose consistency and reprojection residuals where comparable
- Absolute and percentage error for width, length, height after user calibration, using held-out dimensions
- Runtime, GPU VRAM peak, error type, repeat count and hardware/software version
- Ability to correctly save and reload the edited room with a model overlay

**Success means a recognizable room with accurate, reviewable geometry**, not merely a nonempty GLB or a green test badge. Until real-room acceptance passes, call the neural reconstruction *experimental*, not a completed reliable room scanner.

## 5. Known methodology limitations

DA3 Small/Base output is uncalibrated; it can infer incorrect camera poses or speculative visible-surface depth. The current local engine processes only 1–6 photos in one joint batch and does not globally align independent batches. The single-photo mode creates a 2.5D *visible-surface* relief, not unseen walls. Basic Open3D RANSAC candidates are geometric, not semantic room recognition. All accuracy claims require physical measurements, independent reference geometry or a labeled dataset.
