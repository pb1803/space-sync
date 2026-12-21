"""Neural multi-view geometry from local Depth Anything 3 Small/Base.

This converts DA3 *predicted depths and world-to-camera poses* into actual
3D scene coordinates and triangulated observed surface patches. No Poisson
extrapolation, no fake metric scale, no synthetic hidden walls.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import importlib.util
import json
import os
import time

import cv2
import numpy as np

MODEL_IDS = {"small":"depth-anything/DA3-SMALL","base":"depth-anything/DA3-BASE"}
MAX_INTERACTIVE_VIEWS=6
MAX_IMAGE_RES=448


class NeuralError(RuntimeError):
    pass


def model_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("depth_anything_3") is not None


@lru_cache(maxsize=1)
def _load_model(name: str):
    import torch
    from depth_anything_3.api import DepthAnything3
    if name not in MODEL_IDS:
        raise NeuralError("Only the Apache-2.0 DA3 Small and Base checkpoints are allowed")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=DepthAnything3.from_pretrained(MODEL_IDS[name]).to(device=device).eval()
    return model,device


def project_depth_view(
    depth: np.ndarray, color: np.ndarray, intrinsic: np.ndarray,
    extrinsic: np.ndarray, confidence: np.ndarray|None = None,
    resolution: int = 160,
) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Project one predicted depth map to COLMAP/DA3 arbitrary-scale XYZ.

    extrinsic is R|t world-to-camera: x_cam=R*x_world+t
    so row-major world XYZ=(x_cam-t)@R.
    All inputs are at the same pixel grid produced by DA3.
    """
    d=np.asarray(depth,dtype=np.float32)
    img=np.asarray(color,dtype=np.uint8)
    K=np.asarray(intrinsic,dtype=np.float64)
    E=np.asarray(extrinsic,dtype=np.float64)
    if d.ndim!=2 or min(d.shape)<16:
        raise NeuralError("Predicted depth is not a 2D image")
    if img.shape[:2]!=d.shape or img.shape[-1]!=3:
        raise NeuralError("Predicted images and depth maps have inconsistent sizes")
    if K.shape!=(3,3) or E.shape not in ((3,4),(4,4)):
        raise NeuralError("Predicted camera matrices have invalid dimensions")
    if not np.isfinite(K).all() or not np.isfinite(E).all() or abs(K[0,0])<1e-6 or abs(K[1,1])<1e-6:
        raise NeuralError("Predicted camera matrices are degenerate")
    if abs(np.linalg.det(E[:3,:3]))<.5:
        raise NeuralError("Predicted camera rotation is invalid")
    height,width=d.shape
    ncols=min(resolution,width)
    nrows=max(16,round(ncols*height/width))
    small=cv2.resize(d,(ncols,nrows),interpolation=cv2.INTER_AREA)
    spread=max(.001,float(np.nanpercentile(d,95)-np.nanpercentile(d,5)))
    small=cv2.bilateralFilter(small.astype(np.float32),5,spread*.02,2)
    rgb=cv2.resize(img,(ncols,nrows),interpolation=cv2.INTER_AREA)
    if confidence is not None:
        conf=np.asarray(confidence,dtype=np.float32)
        if conf.shape!=d.shape:
            raise NeuralError("Depth confidence and depth map dimensions differ")
        conf=cv2.resize(conf,(ncols,nrows),interpolation=cv2.INTER_AREA)
        valid_conf=conf[np.isfinite(conf)]
        threshold=float(np.quantile(valid_conf,.12)) if len(valid_conf) else float("inf")
        mask=np.isfinite(conf)&(conf>=threshold)
    else:
        mask=np.ones_like(small,dtype=bool)
    mask &= np.isfinite(small)&(small>1e-5)
    yy,xx=np.mgrid[:nrows,:ncols]
    # Intrinsics refer to original processed images; grid samples pixel centers.
    xpx=(xx+.5)*width/ncols-.5
    ypx=(yy+.5)*height/nrows-.5
    xyz_cam=np.stack([
        (xpx-K[0,2])/K[0,0]*small,
        (ypx-K[1,2])/K[1,1]*small,
        small,
    ],axis=-1).reshape(-1,3)
    R=E[:3,:3]
    t=E[:3,3]
    xyz_world=(xyz_cam-t)@R
    mask_flat=mask.reshape(-1)
    vertices=xyz_world.astype(np.float32)
    # Faces only within a locally coherent depth surface. Never stitch views
    # together via arbitrary triangulation in world coordinates.
    faces=[]
    flat_depth=small.reshape(-1)
    for row in range(nrows-1):
        for col in range(ncols-1):
            a=row*ncols+col
            b,c,d_i=a+1,a+ncols,a+ncols+1
            for inds in ((a,c,b),(b,c,d_i)):
                if not (mask_flat[inds[0]] and mask_flat[inds[1]] and mask_flat[inds[2]]):
                    continue
                values=flat_depth[list(inds)]
                if (float(values.max()-values.min())/
                    max(float(values.min()),1e-4)) <= .12:
                    faces.append(inds)
    if not faces:
        raise NeuralError("No coherent visible surface triangles were recovered")
    colors=np.column_stack([rgb.reshape(-1,3),np.full(len(vertices),255,dtype=np.uint8)])
    colors[~mask_flat,3]=0
    return vertices,np.asarray(faces,dtype=np.int64),colors


def _write_binary_ply(path:Path, points:np.ndarray, rgb:np.ndarray) -> None:
    if len(points)!=len(rgb):
        raise NeuralError("PLY RGB count differs from coordinates")
    packed=np.empty(len(points),dtype=[
        ("x","<f4"),("y","<f4"),("z","<f4"),
        ("red","u1"),("green","u1"),("blue","u1"),
    ])
    for k in ("x","y","z"):
        packed[k]=points[:,{"x":0,"y":1,"z":2}[k]]
    for k in ("red","green","blue"):
        packed[k]=rgb[:,{"red":0,"green":1,"blue":2}[k]]
    header=(
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        file.write(packed.tobytes())


def generate_neural_scene(
    photo_paths:list[Path], output:Path, model_name:str,
    resolution:int, progress=lambda stage,percent:None,
) -> dict:
    if model_name not in MODEL_IDS:
        raise NeuralError("Select DA3 Small or Base")
    if not 1 <= len(photo_paths) <= MAX_INTERACTIVE_VIEWS:
        raise NeuralError(f"Interactive inference supports 1–{MAX_INTERACTIVE_VIEWS} views per single aligned batch. Use benchmarking before expanding.")
    if resolution not in (336,392,448):
        raise NeuralError("Resolution must be 336, 392 or 448 pixels")
    if any(not path.is_file() for path in photo_paths):
        raise NeuralError("Capture frame is missing")
    try:
        import torch
        import trimesh
    except ImportError as exc:
        raise NeuralError("Install PyTorch, trimesh and the official depth_anything_3 package") from exc
    start=time.perf_counter()
    progress("Loading local DA3 checkpoint",8)
    try:
        model,device=_load_model(model_name)
    except Exception as exc:
        raise NeuralError(f"Could not load {MODEL_IDS[model_name]}: {exc}") from exc
    output.mkdir(parents=True,exist_ok=True)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    progress("Estimating depth and camera poses",30)
    try:
        with torch.inference_mode():
            pred=model.inference(
                image=[str(p) for p in photo_paths],
                process_res=resolution, export_dir=None,
            )
        if device=="cuda":
            torch.cuda.synchronize()
    except (RuntimeError,MemoryError) as exc:
        if device=="cuda":
            torch.cuda.empty_cache()
        raise NeuralError(
            f"DA3 inference could not fit this batch: {str(exc)[:600]}. "
            "Use Small / 336px / fewer views (1, 2, 4)."
        ) from exc
    depth=np.asarray(pred.depth)
    colors=np.asarray(pred.processed_images)
    Ks=getattr(pred,"intrinsics",None)
    Es=getattr(pred,"extrinsics",None)
    confidence=getattr(pred,"conf",None)
    n=len(photo_paths)
    if depth.ndim!=3 or depth.shape[0]!=n or colors.shape[:3]!=depth.shape:
        raise NeuralError(f"DA3 provided incompatible image/depth shapes: {depth.shape}, {colors.shape}")
    if Ks is None or Es is None:
        if n!=1:
            raise NeuralError("DA3 did not estimate multi-view poses; cannot align the photographs")
        h,w=depth.shape[1:]
        Ks=np.array([[[.9*w,0,w/2],[0,.9*w,h/2],[0,0,1]]],dtype=np.float64)
        Es=np.array([np.column_stack([np.eye(3),np.zeros(3)])])
    Ks=np.asarray(Ks)
    Es=np.asarray(Es)
    if Ks.shape!=(n,3,3) or Es.shape not in ((n,3,4),(n,4,4)):
        raise NeuralError(f"Inconsistent predicted camera poses: {Es.shape}, {Ks.shape}")
    if not np.isfinite(depth).all() or np.nanmedian(depth)<=0:
        raise NeuralError("Predicted depth contains invalid or negative distances")
    progress("Projecting multi-view depth into shared 3D space",67)
    scene=trimesh.Scene()
    clouds=[]
    rgbs=[]
    face_count=0
    for i in range(n):
        verts,faces,rgba=project_depth_view(
            depth[i], colors[i], Ks[i], Es[i],
            confidence[i] if confidence is not None else None,
        )
        face_count+=len(faces)
        visible=np.unique(faces.reshape(-1))
        clouds.append(verts[visible])
        rgbs.append(rgba[visible,:3])
        triangle_mesh=trimesh.Trimesh(vertices=verts,faces=faces,
                                     vertex_colors=rgba,process=False)
        scene.add_geometry(triangle_mesh,geom_name=f"view_{i:02d}")
    merged=np.concatenate(clouds,axis=0)
    merged_rgb=np.concatenate(rgbs,axis=0)
    if len(merged)<200 or not np.isfinite(merged).all():
        raise NeuralError("Predicted geometry did not produce enough finite 3D points")
    progress("Writing observed surfaces and editable-scene inputs",90)
    glb=output/"observed-surfaces.glb"
    scene.export(str(glb),file_type="glb")
    if glb.stat().st_size<1000:
        raise NeuralError("Observed-surface GLB export failed")
    _write_binary_ply(output/"predicted-cloud.ply",merged,merged_rgb)
    # Copy to a standard point-cloud input name for the room-analysis pipeline.
    import shutil
    shutil.copyfile(output/"predicted-cloud.ply",output/"fused.ply")
    if device=="cuda":
        peak_mib=round(torch.cuda.max_memory_reserved()/1048576,1)
    else:
        peak_mib=None
    summary={
        "mode":"neural_multi_view",
        "model":model_name,"model_id":MODEL_IDS[model_name],
        "input_views":n,"process_resolution":resolution,
        "device":device,"observed_vertices":int(len(merged)),
        "visible_triangles":int(face_count),
        "inference_and_export_seconds":round(time.perf_counter()-start,2),
        "cuda_peak_reserved_mib":peak_mib,
        "scene_scale":"arbitrary","world_orientation":"estimated",
        "layout_status":"floor_selection_and_metric_calibration_required",
        "limitations":[
            "Only surfaces observed in the supplied photographs are reconstructed.",
            "Neural depth and camera poses can be inconsistent or contain invented geometry.",
            "Output is uncalibrated; a measured reference is required for room dimensions.",
            "Independent batches cannot be combined without global pose alignment.",
        ],
        "confidence_available":confidence is not None,
    }
    (output/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    progress("Neural reconstruction ready for review",100)
    return summary
