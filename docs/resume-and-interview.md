# Space Sync — Engineering resume & interview notes

**Project title:** Space Sync — Local-first 3D Room Studio and Hybrid Reconstruction Research Prototype

**Verified technologies:** TypeScript, React, Next.js, Three.js, React Three Fiber, Python, FastAPI, OpenCV, NumPy, SQLite, Open3D, COLMAP. Optional pretrained PyTorch Depth Anything 2/3 integrations are experimental; **do not claim trained ML models**.

## Three one-page resume bullets (evidence-based)

- Built a **local-first 3D room planning application** with React Three Fiber and FastAPI, enabling furniture placement, transform gizmos, spatial collision/boundary validation, undo/redo, JSON exchange and SQLite-backed persistence.
- Engineered an **image/video ingestion and 3D reconstruction workflow** using OpenCV overlap diagnostics, COLMAP SIFT/SfM/MVS, and Open3D surface analysis, including quality warnings, source-to-room calibration and recoverable processing jobs.
- Integrated **experimental Depth Anything 3 Small/Base multi-view depth and pose estimation**, creating colored 3D surface exports and a reproducible RTX 3050 benchmark harness; documented a real-room failure baseline (**7 of 12 images registered; 1,587 sparse points**) instead of inventing accuracy gains.

These bullets accurately describe code and evaluation capabilities, but the last should be phrased as **integration/evaluation** rather than "accurately reconstructed arbitrary rooms" until native tests pass. Remove any component whose demonstration is not reproducible on the interview laptop.

## Recruiter pitch (30 seconds)

"Space Sync is a local-first 3D room-planning and computer-vision project. The reliable part is an interactive editor where users can set room dimensions, move furniture, get collision feedback and save their layouts. I also built a reconstruction research pipeline that can preprocess photos, estimate geometry through COLMAP or pretrained depth models, and use a physical reference measurement to create a proposed editable room. A real trial exposed a weak camera-registration failure, so I added capture-quality diagnostics and reproducible evaluation rather than hiding the problem."

## Technical interview explanation (~2 minutes)

"The frontend uses Next.js and React Three Fiber for an interactive 3D scene. Each furniture piece has an oriented 2D footprint. I use the Separating Axis Theorem on rotated rectangles to check overlap, and validate placement against room bounds. The same geometry constraints are enforced in FastAPI before persisting the layout in SQLite. The editor supports history and browser autosave.

For capture, FastAPI accepts signed photo/video files, stores them on the local machine and uses OpenCV to extract frames and calculate basic visual quality metrics. ORB descriptors and RANSAC-based fundamental matrix estimation build a heuristic graph of overlapping images. The original reconstruction path uses COLMAP's SIFT matching, Structure-from-Motion, camera estimation and CUDA-based PatchMatch multi-view stereo, then Open3D for fused cloud filtering and plane candidates.

To investigate failures from sparse camera registration, I integrated pretrained Depth Anything 3 Small/Base. The neural path predicts depth maps and world-to-camera matrices jointly, then back-projects depth into a shared point cloud and a colored GLB of observed surfaces. It does not invent verified hidden geometry. To turn observed surfaces into an editable room, the user identifies the floor, selects two points with a known real distance and reviews estimated rectangular dimensions. Geometry has arbitrary scale before this calibration.

One practical reliability challenge was that the local single-threaded reconstruction worker could be interrupted by an API restart while SQLite still showed the job running. I added startup recovery to transition such jobs into actionable failed states.

The most important unresolved issue is quantitative real-room quality: a 12-photo COLMAP test registered 7 images and produced a fragmented model. The DA3 benchmark is built, but its VRAM and fidelity on the 6 GB RTX 3050 still need native validation. My next research work is multi-batch pose alignment and held-out measured room dimensions."

## Five interviewer questions

**1. Why not simply use a pretrained model for everything?**  
Monocular depth does not observe occluded geometry or recover metric room scale. A pretrained model estimates geometry, while editability, calibration, consistency and validation require separate engineering.

**2. How do rotated furniture collision checks work?**  
Project both rectangles onto the local edge normals of each oriented box. If any axis has a separating gap, they do not overlap. Otherwise reject the placement. Validate on backend as well as frontend.

**3. Why is 0.69 pixel reprojection error not an accuracy guarantee?**  
The metric only describes reprojection residuals in the reconstructed subset. With 7/12 registered views, geometry coverage may be incomplete even when those points are internally consistent.

**4. How do you turn camera-view depths into world coordinates?**  
Use intrinsics to back-project `[(u-cx)z/fx,(v-cy)z/fy,z]` for each pixel, then invert the world-to-camera rigid transform. For a 3×4 `[R|t]` pose, `X_world = R^T (X_camera - t)`. Triangles are formed only within locally coherent per-view depth patches.

**5. What is the hardest trade-off?**  
Visual resemblance vs trustworthy, editable geometry. Dense depth or Poisson meshing can produce surfaces that look plausible without correctly representing walls. Space Sync keeps a separate parametric room model, requires explicit scale calibration and labels neural output experimental.

## Demo workflow for a placement interview

1. Start backend and frontend locally, confirm `/health`.
2. Open the 3D Room Studio: change room dimensions, add a sofa/table, rotate and drag them.
3. Deliberately attempt to overlap two pieces or move one through a wall; show rejection and the corresponding backend test.
4. Undo and redo, export layout JSON, save to SQLite and reload.
5. Show capture thumbnails and overlap diagnostic from a consented example. If GPU models are installed, show neural geometry **only after checking it works**, clearly distinguishing experimental output.
6. Open the evaluation report showing the real 7/12 failure baseline and run/test commands.

**Links:** [GitHub repository](https://github.com/pb1803/space-sync) · [CI](https://github.com/pb1803/space-sync/actions) · [Evaluation methodology](../evals/README.md). No public deployed reconstruction URL is verified.

## Engineering responsibilities and follow-up

- Own work clearly: integration, pipeline orchestration, calibration, frontend, geometry validation and tests.
- Acknowledge upstream COLMAP/Depth Anything/Three.js rather than claiming their algorithms were invented or their foundation models trained by this project.
- Keep native benchmark JSON, GPU driver/PyTorch version, real-room annotated measurements and genuine screenshots for future interview demonstrations.
