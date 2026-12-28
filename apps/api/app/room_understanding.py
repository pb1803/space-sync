"""Phase 6: RANSAC plane candidates and user-confirmed metric room proposal.

The camera/reconstruction frame is arbitrary: no axis is assumed to be gravity.
Never label a plane a floor without the user's confirmation, and never infer
meters without a user-provided physical reference length.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .sfm import ReconstructionError

MAX_PLANES = 8
MAX_SEGMENT_POINTS = 90_000
SCENE_SAMPLE = 4_000


class RoomUnderstandingError(ReconstructionError):
    pass


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < 1e-10 or not np.isfinite(length):
        raise RoomUnderstandingError("Cannot normalize degenerate plane geometry")
    return vector / length


def _round_vec(vector: np.ndarray, digits: int = 6) -> list[float]:
    return [round(float(x), digits) for x in vector]


def plane_descriptor(
    coefficients: list[float] | np.ndarray,
    inliers: np.ndarray,
    index: int,
    total_points: int,
) -> dict:
    """Summarize a candidate plane in COLMAP coordinates without semantic claims."""
    points = np.asarray(inliers, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 20:
        raise RoomUnderstandingError("Not enough points to define a reliable candidate plane")
    coeffs = np.asarray(coefficients, dtype=np.float64)
    if coeffs.shape != (4,):
        raise RoomUnderstandingError("Expected ax+by+cz+d=0 plane coefficients")
    normal = _unit(coeffs[:3])
    offset = float(coeffs[3]) / float(np.linalg.norm(coeffs[:3]))
    center = np.median(points, axis=0)
    center = center - (float(np.dot(center, normal)) + offset) * normal
    demeaned = points - center

    # Principal axis in the plane, not an assumed x/y/z direction.
    _, _, directions = np.linalg.svd(demeaned, full_matrices=False)
    tangent = _unit(directions[0] - np.dot(directions[0], normal) * normal)
    bitangent = _unit(np.cross(normal, tangent))
    u = demeaned @ tangent
    v = demeaned @ bitangent
    u_min, u_max = np.quantile(u, [.02, .98])
    v_min, v_max = np.quantile(v, [.02, .98])
    corners = [
        center + a * tangent + b * bitangent
        for a, b in [(u_min, v_min), (u_max, v_min), (u_max, v_max), (u_min, v_max)]
    ]
    span_u = max(0., float(u_max-u_min))
    span_v = max(0., float(v_max-v_min))
    residual = np.abs(points @ normal + offset)
    return {
        "id": index,
        "normal": _round_vec(normal),
        "offset": round(offset, 7),
        "center": _round_vec(center),
        "tangent": _round_vec(tangent),
        "extent": [round(span_u, 6), round(span_v, 6)],
        "area_units2": round(span_u * span_v, 6),
        "support_points": int(len(points)),
        "support_fraction": round(len(points) / total_points, 5),
        "mean_plane_residual": round(float(np.mean(residual)), 7),
        "corners": [_round_vec(p) for p in corners],
        "semantic": "unclassified",
    }


def analyze_dense_cloud(
    cloud_path: Path,
    output_path: Path,
    progress=lambda name, value: None,
) -> dict:
    """Detect geometric plane candidates in the real COLMAP fused point cloud."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RoomUnderstandingError("Open3D is required. Install requirements-dense.txt") from exc

    cloud = o3d.io.read_point_cloud(str(cloud_path))
    count = len(cloud.points)
    if count < 600:
        raise RoomUnderstandingError("At least 600 dense points are needed to identify room planes")
    points = np.asarray(cloud.points, dtype=np.float64)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if len(points) < 600:
        raise RoomUnderstandingError("Point cloud contains too few valid 3D observations")
    rng = np.random.default_rng(1803)
    if len(points) > MAX_SEGMENT_POINTS:
        points = points[rng.choice(len(points), MAX_SEGMENT_POINTS, replace=False)]
    extent = np.ptp(points, axis=0)
    diagonal = float(np.linalg.norm(extent))
    if not np.isfinite(diagonal) or diagonal < 1e-5:
        raise RoomUnderstandingError("Reconstructed scene has degenerate geometric dimensions")
    threshold = max(1e-5, diagonal * .004)
    progress("Searching reconstructed scene for planar surfaces", 15)

    remaining = o3d.geometry.PointCloud()
    remaining.points = o3d.utility.Vector3dVector(points)
    minimum_support = max(160, int(len(points) * .012))
    planes = []
    for i in range(MAX_PLANES):
        if len(remaining.points) < minimum_support * 2:
            break
        model, indices = remaining.segment_plane(
            distance_threshold=threshold, ransac_n=3, num_iterations=1100,
        )
        if len(indices) < minimum_support:
            break
        subset = np.asarray(remaining.points)[indices]
        try:
            item = plane_descriptor(model, subset, i, len(points))
        except RoomUnderstandingError:
            break
        if item["area_units2"] > threshold * threshold * 40:
            planes.append(item)
        remaining = remaining.select_by_index(indices, invert=True)
        progress(f"Identified {len(planes)} candidate planes", 16 + int((i + 1) / MAX_PLANES * 76))
    if not planes:
        raise RoomUnderstandingError(
            "No reliable planar surfaces detected. Capture more visible wall and floor areas."
        )

    # Physical classification is deliberately withheld until a floor is selected.
    planes.sort(key=lambda p: p["area_units2"] * math.sqrt(max(1, p["support_points"])), reverse=True)
    for i, plane in enumerate(planes):
        plane["id"] = i
    sample = points[rng.choice(len(points), min(SCENE_SAMPLE, len(points)), replace=False)]
    result = {
        "status": "completed",
        "source": "actual_colmap_dense_point_cloud",
        "total_source_points": count,
        "sampled_points": len(points),
        "ransac_distance_threshold_colmap": round(threshold, 7),
        "planes": planes,
        "scene_sample": [_round_vec(point) for point in sample],
        "scene_bounds": {
            "min": _round_vec(points.min(axis=0)),
            "max": _round_vec(points.max(axis=0)),
        },
        "note": "Plane candidates are not yet floor/wall labels. Choose the true floor and a measured reference.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result), encoding="utf-8")
    progress("Plane analysis ready for review", 100)
    return result


def _safe_reference(value: list[float], name: str, bounds: dict) -> np.ndarray:
    p = np.asarray(value, dtype=np.float64)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise RoomUnderstandingError(f"{name} must contain 3 finite 3D coordinates")
    low = np.array(bounds["min"], dtype=float)
    high = np.array(bounds["max"], dtype=float)
    pad = max(1e-6, float(np.linalg.norm(high - low)) * .15)
    if np.any(p < low - pad) or np.any(p > high + pad):
        raise RoomUnderstandingError(
            f"{name} is outside the reconstructed scene. Select a point on the actual model."
        )
    return p


def propose_editable_room(
    analysis: dict,
    floor_plane_id: int,
    reference_a: list[float],
    reference_b: list[float],
    measured_distance_m: float,
    flip_up: bool = False,
) -> dict:
    """Project an explicitly selected floor into a metric rectangular layout.

    Uses the observed floor patch footprint and cloud height. Values are
    **estimates**; the user must approve them before applying to the editor.
    """
    planes = analysis["planes"]
    matches = [plane for plane in planes if plane["id"] == floor_plane_id]
    if not matches:
        raise RoomUnderstandingError("Select a plane from the detected candidate list")
    if not math.isfinite(measured_distance_m) or not .1 <= measured_distance_m <= 30:
        raise RoomUnderstandingError("Measured reference must be between 0.1 and 30 meters")
    a = _safe_reference(reference_a, "First reference point", analysis["scene_bounds"])
    b = _safe_reference(reference_b, "Second reference point", analysis["scene_bounds"])
    baseline = float(np.linalg.norm(b-a))
    scene_extent = float(np.linalg.norm(
        np.asarray(analysis["scene_bounds"]["max"]) - analysis["scene_bounds"]["min"]
    ))
    if baseline < max(1e-7, scene_extent * .005):
        raise RoomUnderstandingError("Reference points are too close; select two separated locations")
    scale = measured_distance_m / baseline
    if not math.isfinite(scale) or scale <= 0:
        raise RoomUnderstandingError("Invalid reference scale")

    floor = matches[0]
    floor_center = np.asarray(floor["center"], dtype=float)
    normal = _unit(np.asarray(floor["normal"], dtype=float))
    sample = np.asarray(analysis["scene_sample"], dtype=float)
    if sample.ndim != 2 or sample.shape[1] != 3 or len(sample) < 30:
        raise RoomUnderstandingError("Insufficient point-cloud evidence for room dimensions")

    signed = (sample-floor_center) @ normal
    positive_span = max(0., float(np.quantile(signed, .95)))
    negative_span = max(0., -float(np.quantile(signed, .05)))
    # Orientation of SfM normals is arbitrary; orient toward main interior evidence.
    up = normal if positive_span >= negative_span else -normal
    if flip_up:
        up = -up
    depths = (sample - floor_center) @ up

    # Use the normal of a large near-vertical planar candidate for in-plane axes.
    possible_walls = [
        plane for plane in planes if plane["id"] != floor_plane_id
        and abs(float(np.dot(np.asarray(plane["normal"]), up))) <= .38
    ]
    possible_walls.sort(key=lambda x: x["area_units2"], reverse=True)
    if possible_walls:
        wall_normal = np.asarray(possible_walls[0]["normal"], dtype=float)
        x_axis = _unit(wall_normal - float(wall_normal @ up) * up)
    else:
        tangent = np.asarray(floor["tangent"], dtype=float)
        x_axis = _unit(tangent - float(tangent @ up) * up)
    z_axis = _unit(np.cross(x_axis, up))
    floor_corners = np.asarray(floor["corners"], dtype=np.float64)
    rel = floor_corners - floor_center
    horizontal_x = rel @ x_axis
    horizontal_z = rel @ z_axis
    # Align the 3D reference mesh to a centered editor floor at y=0.
    midpoint_x = float((horizontal_x.min() + horizontal_x.max()) / 2)
    midpoint_z = float((horizontal_z.min() + horizontal_z.max()) / 2)
    room_origin = floor_center + midpoint_x * x_axis + midpoint_z * z_axis
    width_units = float(np.ptp(horizontal_x))
    length_units = float(np.ptp(horizontal_z))
    # Estimate positive room height using robust (not max) scene extents.
    height_units = max(0., float(np.quantile(depths, .95)))
    width_m = width_units * scale
    length_m = length_units * scale
    height_m = height_units * scale

    warnings = [
        "Dimensions are estimated from visible geometry and one user-measured reference.",
        "Occluded or incomplete floors may make the estimated footprint too small.",
        "Confirm and adjust width, length and height in the editor before adding furniture.",
    ]
    if not possible_walls:
        warnings.append("No near-vertical wall candidates were detected; floor orientation is uncertain.")
    if min(width_m, length_m, height_m) < 1 or max(width_m, length_m, height_m) > 20:
        raise RoomUnderstandingError(
            f"Estimated dimensions ({width_m:.2f} × {length_m:.2f} × {height_m:.2f} m) "
            "are outside editor limits of 1–20 m. Check reference measurement, floor or orientation."
        )
    sem = []
    for plane in planes:
        plane_n = _unit(np.asarray(plane["normal"], dtype=float))
        dot = abs(float(plane_n @ up))
        displacement = float((np.asarray(plane["center"]) - floor_center) @ up) * scale
        if plane["id"] == floor_plane_id:
            label = "floor"
        elif dot < .38:
            label = "wall_candidate"
        elif dot > .88 and displacement > .75:
            label = "ceiling_candidate"
        else:
            label = "unclassified"
        sem.append({
            "id": plane["id"], "label": label,
            "orientation_agreement": round(dot, 4),
            "height_from_floor_m": round(displacement, 3),
        })

    # Rectangular editor preview, not a floor mesh. No phantom furniture or doors.
    proposed = {
        "name": "Room from scan",
        "width": round(width_m, 2),
        "length": round(length_m, 2),
        "height": round(height_m, 2),
        "items": [],
    }
    return {
        "proposal": proposed,
        "calibration": {
            "floor_plane_id": floor_plane_id,
            "measured_distance_m": measured_distance_m,
            "measured_baseline_colmap_units": round(baseline, 7),
            "meters_per_colmap_unit": round(scale, 8),
            "flip_up": flip_up,
        },
        "room_basis": {
            "origin_xyz_colmap": _round_vec(room_origin),
            "up": _round_vec(up),
            "width_axis": _round_vec(x_axis),
            "length_axis": _round_vec(z_axis),
        },
        "surface_labels": sem,
        "warnings": warnings,
        "status": "awaiting_user_confirmation",
        "note": "Review required: this is a parametric rectangular approximation, not a calibrated textured mesh.",
    }


def draft_room_from_dimensions(
    analysis: dict, width_m: float, length_m: float, height_m: float,
    floor_id: int | None = None,
) -> dict:
    """Make an editable room shell from a *user-supplied* approximate size.

    The point cloud supplies orientation and origin only. The supplied sizes
    are explicitly not measurements inferred from learned depth. The user may
    correct the floor candidate in the advanced workflow.
    """
    if not all(math.isfinite(x) and 1 <= x <= 20 for x in (width_m,length_m,height_m)):
        raise RoomUnderstandingError("Room width, length and height must be 1–20 meters")
    planes=analysis.get("planes",[])
    if not planes:
        raise RoomUnderstandingError(
            "Not enough consistent surfaces to identify a floor. "
            "Try better overlapping photographs or create the room manually."
        )
    if floor_id is None:
        # Structural approximation only; the largest observed plane is not
        # guaranteed to represent the floor.
        chosen=max(planes,key=lambda p:float(p["area_units2"]))
    else:
        chosen=next((p for p in planes if p["id"]==floor_id),None)
        if chosen is None:raise RoomUnderstandingError("Selected floor plane is invalid")
    normal=_unit(np.asarray(chosen["normal"],dtype=float))
    center=np.asarray(chosen["center"],dtype=float)
    sample=np.asarray(analysis["scene_sample"],dtype=float)
    if sample.ndim!=2 or sample.shape[1]!=3 or len(sample)<30:
        raise RoomUnderstandingError("Insufficient point-cloud evidence for floor orientation")
    projected=(sample-center)@normal
    pos=float(np.quantile(projected,.95))
    neg=float(-np.quantile(projected,.05))
    up=normal if pos>=neg else -normal
    walls=[plane for plane in planes if plane["id"]!=chosen["id"]
           and abs(float(np.dot(np.asarray(plane["normal"]),up)))<.38]
    if walls:
        wall_n=np.asarray(max(walls,key=lambda p:p["area_units2"])["normal"],dtype=float)
        x_axis=_unit(wall_n-float(wall_n@up)*up)
    else:
        tangent=np.asarray(chosen["tangent"],dtype=float)
        x_axis=_unit(tangent-float(tangent@up)*up)
    z_axis=_unit(np.cross(x_axis,up))
    corners=np.asarray(chosen["corners"],dtype=float)
    along_x=(corners-center)@x_axis
    along_z=(corners-center)@z_axis
    observed_width=float(np.ptp(along_x))
    if observed_width<1e-5 or not math.isfinite(observed_width):
        raise RoomUnderstandingError("Detected floor span is too small for a room")
    origin=(center+x_axis*(float(along_x.min()+along_x.max())/2)
                  +z_axis*(float(along_z.min()+along_z.max())/2))
    return {
        "proposal":{
            "name":"Room from photos",
            "width":round(float(width_m),2),
            "length":round(float(length_m),2),
            "height":round(float(height_m),2),
            "items":[],
        },
        "scale":float(width_m/observed_width),
        "floor_plane_id":int(chosen["id"]),
        "room_basis":{
            "origin_xyz_colmap":_round_vec(origin),
            "up":_round_vec(up),
            "width_axis":_round_vec(x_axis),
            "length_axis":_round_vec(z_axis),
        },
        "status":"approximate_room_for_review",
        "warnings":[
            "Dimensions are supplied by you, not automatically measured from photos.",
            "The floor was guessed from candidate planes; verify its orientation in the 3D editor.",
            "Scanned geometry may be incomplete and should not be treated as a floor plan.",
        ],
    }
