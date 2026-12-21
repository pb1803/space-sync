"""Phase 5: real COLMAP multi-view stereo fusion and Open3D surface meshing.

No generated geometry is substituted when reconstruction fails.
Requires CUDA-enabled COLMAP for PatchMatch stereo and optional dense dependencies:
    pip install -r requirements-dense.txt
Dense coordinates inherit COLMAP's arbitrary scale and axes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal
import importlib.util
import json
import math
import re

import numpy as np

from .sfm import ReconstructionError, execute_colmap, find_colmap
from .quality import assess_dense_quality

Quality = Literal["low_vram", "balanced", "detailed"]


@dataclass(frozen=True)
class DensePreset:
    image_size: int
    poisson_depth: int
    max_points: int
    max_triangles: int
    max_source_views: int
    geometric_consistency: bool


PRESETS: dict[str, DensePreset] = {
    # Conservative first attempt for 4GB RTX 3050 laptops.
    "low_vram": DensePreset(768, 7, 75000, 100000, 8, False),
    "balanced": DensePreset(1024, 8, 130000, 160000, 12, True),
    "detailed": DensePreset(1400, 9, 220000, 250000, 20, True),
}


def dense_dependencies_available() -> bool:
    return (
        importlib.util.find_spec("open3d") is not None
        and importlib.util.find_spec("trimesh") is not None
    )


def sparse_input_model(sparse_root: Path) -> Path:
    """Use the exact binary sparse model chosen by Phase 4, if recorded."""
    metadata_path = sparse_root / "result.json"
    recorded = None
    if metadata_path.is_file():
        recorded = json.loads(metadata_path.read_text(encoding="utf-8")).get("selected_sparse_model")
    if recorded is not None:
        if not isinstance(recorded, str) or not recorded.isdigit():
            raise ReconstructionError("Invalid recorded sparse model identifier")
        model = sparse_root / "sparse" / recorded
        if not (model / "images.bin").is_file():
            raise ReconstructionError("Selected COLMAP sparse model is missing")
        return model

    # Compatibility with older Phase 4 captures that did not record model ID.
    root = sparse_root / "sparse"
    candidates = [
        p for p in root.iterdir()
        if p.is_dir() and (p / "images.bin").is_file()
    ] if root.is_dir() else []
    if not candidates:
        raise ReconstructionError("Phase 4 sparse model files are missing")
    return max(candidates, key=lambda p: (p / "images.bin").stat().st_size)


def limit_patchmatch_sources(configuration: Path, max_views: int) -> None:
    """Limit COLMAP automatic source-image selection to control 3050 VRAM."""
    if not configuration.is_file():
        raise ReconstructionError("Undistortion did not create stereo/patch-match.cfg")
    text = configuration.read_text(encoding="utf-8")
    limited = re.sub(
        r"(__auto__,\s*)(\d+)",
        lambda m: m.group(1) + str(min(int(m.group(2)), max_views)),
        text,
    )
    configuration.write_text(limited, encoding="utf-8")


def colmap_command(
    executable: str, command: str, args: list[str],
    *, required_options: list[str],
) -> None:
    """Avoid silently using unsupported flags on an installed COLMAP version."""
    import subprocess
    try:
        help_result = subprocess.run(
            [executable, command, "--help"], capture_output=True,
            text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReconstructionError(f"Could not inspect COLMAP {command}: {exc}") from exc
    output = help_result.stdout + help_result.stderr
    if help_result.returncode != 0:
        raise ReconstructionError(f"COLMAP {command} --help failed: {output[-400:]}")
    missing = [flag for flag in required_options if flag not in output]
    if missing:
        raise ReconstructionError(
            f"COLMAP {command} does not support required options {missing}; check installed COLMAP version"
        )
    execute_colmap(executable, command, args)


def build_mesh(
    fused_ply: Path,
    output_dir: Path,
    preset: DensePreset,
    progress: Callable[[str, int], None],
) -> dict:
    """Downsample/clean a fused cloud, Poisson mesh it, then export colored GLB."""
    try:
        import open3d as o3d
        import trimesh
    except ImportError as exc:
        raise ReconstructionError(
            "Dense meshing requires Open3D and trimesh. Install requirements-dense.txt."
        ) from exc

    cloud = o3d.io.read_point_cloud(str(fused_ply))
    raw_points = len(cloud.points)
    if raw_points < 250:
        raise ReconstructionError("Dense stereo fusion produced too few valid points")
    progress("Filtering noisy fused points", 76)

    # Downsample before outlier detection to put an upper bound on CPU and RAM.
    if raw_points > preset.max_points:
        ratio = max(1, math.ceil(raw_points / preset.max_points))
        cloud = cloud.uniform_down_sample(ratio)
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.5)
    retained = len(cloud.points)
    if retained < 250:
        raise ReconstructionError("Too few dense points survived noise filtering")

    if not cloud.has_normals():
        cloud.estimate_normals(
            o3d.geometry.KDTreeSearchParamKNN(knn=24)
        )
        try:
            cloud.orient_normals_consistent_tangent_plane(k=20)
        except RuntimeError as exc:
            raise ReconstructionError(f"Could not orient point-cloud normals: {exc}") from exc
    cloud.normalize_normals()
    progress("Reconstructing surface with Open3D Poisson", 84)
    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            cloud, depth=preset.poisson_depth, scale=1.05,
        )
    except RuntimeError as exc:
        raise ReconstructionError(f"Open3D Poisson meshing failed: {exc}") from exc
    if len(mesh.triangles) < 20:
        raise ReconstructionError("Poisson meshing produced too few triangles")

    # Trim weakly supported extrapolated regions and restrict to observed extent.
    distribution = np.asarray(densities, dtype=np.float64)
    if distribution.size == len(mesh.vertices) and distribution.size > 0:
        threshold = float(np.quantile(distribution, 0.04))
        mesh.remove_vertices_by_mask(distribution < threshold)
    observed = cloud.get_axis_aligned_bounding_box()
    extent = observed.get_extent()
    margin = np.maximum(extent * 0.05, 1e-5)
    crop_box = o3d.geometry.AxisAlignedBoundingBox(
        observed.min_bound - margin, observed.max_bound + margin
    )
    mesh = mesh.crop(crop_box)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > preset.max_triangles:
        mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=preset.max_triangles
        )
    if len(mesh.triangles) < 20:
        raise ReconstructionError("Mesh became empty after density trimming and cleanup")
    labels, counts, _ = mesh.cluster_connected_triangles()
    component_count = len(counts)
    largest_ratio = (max(int(count) for count in counts) / len(mesh.triangles)
                     if component_count else 0.0)
    mesh.compute_vertex_normals()

    progress("Exporting colored PLY and browser-ready GLB", 94)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_ply = output_dir / "clean-mesh.ply"
    if not o3d.io.write_triangle_mesh(str(clean_ply), mesh, write_ascii=False):
        raise ReconstructionError("Could not write the generated mesh PLY")

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    rgb = np.asarray(mesh.vertex_colors)
    if rgb.shape != (len(vertices), 3):
        rgb = np.full((len(vertices), 3), 0.7, dtype=np.float64)
    rgba = np.column_stack([
        np.clip(rgb * 255.0, 0, 255).astype(np.uint8),
        np.full(len(vertices), 255, dtype=np.uint8),
    ])
    model = trimesh.Trimesh(
        vertices=vertices, faces=triangles, vertex_colors=rgba, process=False
    )
    glb_path = output_dir / "reconstructed-room.glb"
    model.export(str(glb_path), file_type="glb")
    if glb_path.stat().st_size < 500:
        raise ReconstructionError("Generated GLB file is not usable")
    bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
    return {
        "raw_fused_points": raw_points,
        "filtered_points": retained,
        "mesh_vertices": int(len(vertices)),
        "mesh_triangles": int(len(triangles)),
        "mesh_components": component_count,
        "largest_component_fraction": round(largest_ratio, 4),
        "glb_bytes": int(glb_path.stat().st_size),
        "bounds_colmap_units": bounds.tolist(),
        "surface_method": "Open3D Poisson",
    }


def run_dense_reconstruction(
    sparse_root: Path,
    output_root: Path,
    quality: Quality,
    progress: Callable[[str, int], None],
) -> dict:
    """Run dense MVS using the exact sparse poses from the completed Phase 4 job."""
    if quality not in PRESETS:
        raise ReconstructionError("Unknown dense quality preset")
    executable = find_colmap()
    if not executable:
        raise ReconstructionError("COLMAP is not installed or cannot be found on PATH")
    if not dense_dependencies_available():
        raise ReconstructionError("Install Open3D and trimesh from requirements-dense.txt")
    preset = PRESETS[quality]
    model_path = sparse_input_model(sparse_root)
    images_path = sparse_root / "images"
    if not images_path.is_dir() or not any(images_path.glob("*.jpg")):
        raise ReconstructionError("Phase 4 preprocessed images are missing")

    output_root.mkdir(parents=True, exist_ok=True)
    workspace = output_root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)

    progress("Undistorting registered camera views", 12)
    colmap_command(
        executable,
        "image_undistorter",
        [
            "--image_path", str(images_path),
            "--input_path", str(model_path),
            "--output_path", str(workspace),
            "--output_type", "COLMAP",
            "--max_image_size", str(preset.image_size),
        ],
        required_options=["--max_image_size", "--output_type"],
    )

    limit_patchmatch_sources(
        workspace / "stereo" / "patch-match.cfg", preset.max_source_views
    )
    progress("Computing multi-view stereo depth maps on GPU", 35)
    colmap_command(
        executable,
        "patch_match_stereo",
        [
            "--workspace_path", str(workspace),
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.max_image_size", str(preset.image_size),
            "--PatchMatchStereo.geom_consistency",
            "1" if preset.geometric_consistency else "0",
            "--PatchMatchStereo.gpu_index", "0",
        ],
        required_options=[
            "--PatchMatchStereo.max_image_size",
            "--PatchMatchStereo.geom_consistency",
            "--PatchMatchStereo.gpu_index",
        ],
    )

    depth_dir = workspace / "stereo" / "depth_maps"
    depth_count = len(list(depth_dir.glob("*.bin"))) if depth_dir.is_dir() else 0
    if depth_count == 0:
        raise ReconstructionError(
            "COLMAP produced no depth maps. Check GPU/CUDA support and image overlap."
        )
    progress("Fusing depth and normals into a dense 3D point cloud", 63)
    fused_ply = output_root / "fused.ply"
    colmap_command(
        executable,
        "stereo_fusion",
        [
            "--workspace_path", str(workspace),
            "--workspace_format", "COLMAP",
            "--input_type", "geometric" if preset.geometric_consistency else "photometric",
            "--output_path", str(fused_ply),
            "--StereoFusion.max_image_size", str(preset.image_size),
        ],
        required_options=["--input_type", "--StereoFusion.max_image_size"],
    )
    if not fused_ply.is_file() or fused_ply.stat().st_size < 100:
        raise ReconstructionError("COLMAP did not generate a usable dense fused point cloud")

    mesh_stats = build_mesh(fused_ply, output_root, preset, progress)
    assessment = assess_dense_quality(
        mesh_stats["raw_fused_points"], mesh_stats["mesh_triangles"],
        mesh_stats.get("mesh_components", 1),
        mesh_stats.get("largest_component_fraction", 1.0),
    )
    result = {
        "quality": quality,
        "mesh_assessment": assessment,
        "image_max_size": preset.image_size,
        "depth_maps": depth_count,
        "geometric_consistency": preset.geometric_consistency,
        **mesh_stats,
        "geometry_scale": "uncalibrated",
        "note": (
            "Dense, colored, non-textured surface approximation. "
            "Coordinates and measurements have arbitrary SfM scale and orientation. "
            "Wall and floor semantics are not yet editable."
        ),
    }
    (output_root / "metrics.json").write_text(json.dumps(result), encoding="utf-8")
    progress("Dense reconstruction completed", 100)
    return result
