"""Local single-view 2.5D reconstruction using Depth Anything V2 Small.

The downloaded pretrained checkpoint is used *locally*; inference does not call
an external image API. This module never claims to recover unseen room geometry
or metric measurements from a single photograph.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import importlib.util
import json
import math
import os

import cv2
import numpy as np

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
NOTE = (
    "Single-photo 2.5D depth relief, not a complete 3D room. "
    "Unseen walls, hidden surfaces, floor plan and metric distances cannot "
    "be established from this image."
)


class SingleViewError(ValueError):
    pass


def inference_available() -> bool:
    return all(importlib.util.find_spec(name) is not None
               for name in ("torch", "transformers", "PIL", "trimesh"))


@lru_cache(maxsize=1)
def load_depth_model():
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as exc:
        raise SingleViewError(
            "Install optional local depth dependencies with requirements-inference.txt"
        ) from exc
    model_id = os.environ.get("SPACE_SYNC_DEPTH_MODEL", MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Download weights on first run only. Offline use works after caching.
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model = model.eval().to(device)
    return processor, model, device, model_id


def infer_relative_depth(image):
    import torch

    processor, model, device, model_id = load_depth_model()
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        prediction = model(**inputs).predicted_depth
    depth = prediction[0].detach().float().cpu().numpy()
    if depth.ndim != 2 or depth.size < 100:
        raise SingleViewError("Depth model returned an invalid depth map")
    return depth, device, model_id


def depth_to_relief(depth: np.ndarray, columns: int = 160):
    """Generate a discontinuity-aware view-dependent surface, no false back wall.

    Predicted Depth Anything V2 values are *relative*, not meters. We rescale
    them into visual-only scene units and project them with an approximate FOV.
    """
    source = np.asarray(depth, dtype=np.float32)
    if source.ndim != 2 or min(source.shape) < 12:
        raise SingleViewError("Depth image must be a 2D map with at least 12 pixels per side")
    finite = source[np.isfinite(source)]
    if len(finite) < source.size * .95:
        raise SingleViewError("Too many invalid depth predictions")
    low, high = (float(v) for v in np.quantile(finite, [.03, .97]))
    if high - low <= 1e-5:
        raise SingleViewError("Depth prediction contains no usable variation")
    normalized = np.clip((np.nan_to_num(source, nan=low, posinf=high, neginf=low) - low)
                         / (high - low), 0, 1)
    # Upscale high values as nearer, using arbitrary visual distances.
    height, width = source.shape
    ncols = min(columns, width)
    nrows = max(24, min(128, int(round(ncols * height / width))))
    normalized = cv2.resize(normalized, (ncols, nrows), interpolation=cv2.INTER_AREA)
    normalized = cv2.bilateralFilter(normalized.astype(np.float32), 5, .08, 3)
    view_distance = (1.0 + 3.0 * (1.0 - normalized)).astype(np.float32)
    v, u = np.mgrid[0:nrows, 0:ncols]
    u = u.astype(np.float32) / (ncols - 1)
    v = v.astype(np.float32) / (nrows - 1)
    aspect = width / height
    half_fov_x_tan = math.tan(math.radians(65) / 2)
    x = (u - .5) * 2 * half_fov_x_tan * view_distance
    y = (.5 - v) * 2 * half_fov_x_tan / aspect * view_distance
    z = -view_distance
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([u, 1 - v], axis=-1).reshape(-1, 2).astype(np.float32)
    triangles: list[tuple[int, int, int]] = []
    # Remove faces crossing sudden depth discontinuities (e.g. sofa edge).
    for row in range(nrows - 1):
        for col in range(ncols - 1):
            a = row * ncols + col
            b, c, d = a + 1, a + ncols, a + ncols + 1
            for tri in ((a, c, b), (b, c, d)):
                depth_range = float(np.ptp(view_distance.reshape(-1)[list(tri)]))
                if depth_range <= .42:
                    triangles.append(tri)
    if len(triangles) < 100:
        raise SingleViewError("Depth transitions are too abrupt for a continuous relief mesh")
    return vertices, np.asarray(triangles, dtype=np.int64), uv, normalized


def run_single_photo(source_file: Path, output_dir: Path, progress):
    if not source_file.is_file():
        raise SingleViewError("The selected photo is no longer available")
    try:
        from PIL import Image, ImageOps
        import trimesh
    except ImportError as exc:
        raise SingleViewError(
            "Install requirements-inference.txt for image-textured 2.5D GLB export"
        ) from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    progress("Loading local single-view depth model", 8)
    try:
        with Image.open(source_file) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
    except OSError as exc:
        raise SingleViewError("Cannot decode the selected source photograph") from exc
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    progress("Estimating relative depth from photograph", 32)
    try:
        depth, device, model_id = infer_relative_depth(image)
    except Exception as exc:
        raise SingleViewError(
            f"Local depth inference failed: {exc}. Check model download and GPU memory."
        ) from exc
    progress("Building photo-textured view surface", 69)
    depth = cv2.resize(depth.astype(np.float32), image.size, interpolation=cv2.INTER_CUBIC)
    vertices, faces, uv, normalized = depth_to_relief(depth)
    material = trimesh.visual.texture.TextureVisuals(
        uv=uv, image=image
    )
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=faces, visual=material, process=False
    )
    target = output_dir / "view-relief.glb"
    mesh.export(str(target), file_type="glb")
    if target.stat().st_size < 500:
        raise SingleViewError("Exported GLB is unexpectedly small")
    heatmap = (np.clip(normalized, 0, 1) * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)
    preview = cv2.resize(heatmap, image.size, interpolation=cv2.INTER_LINEAR)
    if not cv2.imwrite(str(output_dir / "depth-preview.jpg"), preview):
        raise SingleViewError("Could not save relative-depth preview")
    result = {
        "mode": "single_photo_relief",
        "depth_type": "relative",
        "scale": "not_metric",
        "source_image": source_file.name,
        "model_id": model_id,
        "compute_device": device,
        "vertices": len(vertices),
        "triangles": len(faces),
        "note": NOTE,
    }
    (output_dir / "metrics.json").write_text(json.dumps(result), encoding="utf-8")
    progress("Single-photo model ready for exploration", 100)
    return result
