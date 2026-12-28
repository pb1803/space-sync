"""Quality-gated COLMAP room reconstruction from existing photos.

This is a separate, opt-in baseline to compare with the original DA3
multi-batch mesh. It never silently falls back to invented geometry.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import traceback

from app.sfm import run_sparse_reconstruction, ReconstructionError
from app.dense import run_dense_reconstruction
from app.room_understanding import analyze_dense_cloud, draft_room_from_dimensions

PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def select_photos(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"Photo directory does not exist: {directory}")
    photos = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in PHOTO_EXTENSIONS
        and not p.stem.startswith("original-")
        and not p.stem.endswith("-preview")
    )
    if not 3 <= len(photos) <= 30:
        raise ValueError(f"Expected 3–30 processed photos, found {len(photos)}")
    return photos


def camera_quality(result: dict, minimum_fraction: float = .75,
                   maximum_error: float = 3.0) -> dict:
    """Gate on actual SfM registration and sparse reprojection quality."""
    input_count = int(result["input_images"])
    registered = int(result["registered_images"])
    points = int(result["sparse_points"])
    error = result.get("mean_reprojection_error_pixels")
    fraction = registered / input_count if input_count else 0
    issues = []
    if fraction < minimum_fraction:
        issues.append(f"Only {registered}/{input_count} cameras registered ({fraction:.1%})")
    if points < 500:
        issues.append(f"Only {points} sparse 3D points reconstructed")
    if error is None or not math.isfinite(float(error)) or float(error) > maximum_error:
        issues.append(f"Sparse reprojection error is {error!r} px (limit {maximum_error:g} px)")
    return {
        "status": "pass" if not issues else "insufficient_camera_geometry",
        "registered_cameras": registered,
        "input_cameras": input_count,
        "registration_fraction": round(fraction, 4),
        "sparse_points": points,
        "mean_reprojection_error_pixels": error,
        "requirements": {
            "minimum_registration_fraction": minimum_fraction,
            "minimum_sparse_points": 500,
            "maximum_mean_reprojection_error_pixels": maximum_error,
        },
        "issues": issues,
    }


def prepare_capture(photos: list[Path], workdir: Path) -> tuple[dict, Path]:
    """Make a clean, RGB JPG image set for the existing COLMAP worker."""
    import cv2

    capture_dir = workdir / "capture"
    capture_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, src in enumerate(photos):
        image = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if image is None:
            raise ReconstructionError(f"Cannot decode photo: {src.name}")
        height, width = image.shape[:2]
        filename = f"frame-{i:03d}.jpg"
        if not cv2.imwrite(str(capture_dir / filename), image,
                           [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise ReconstructionError(f"Cannot prepare photo: {src.name}")
        frames.append({"filename": filename, "width": width, "height": height})
    capture = {"source_type": "photos", "frames": frames}
    return capture, capture_dir


def export_room_shell(proposal: dict, destination: Path) -> None:
    """Export editable room *envelope*, not photogrammetric object geometry.

    Uses user-estimated dimensions after explicit floor-plane confirmation.
    Editor coordinates: X width, Y vertical, Z length, origin at room center.
    """
    import trimesh
    width = float(proposal["width"])
    length = float(proposal["length"])
    height = float(proposal["height"])
    if not all(math.isfinite(v) and 1 <= v <= 20 for v in (width, length, height)):
        raise ValueError("Room dimensions must be finite and within 1–20 meters")
    thickness = .06
    specs = [
        ((width, thickness, length), (0, -thickness / 2, 0), [220, 208, 183, 255]),
        ((thickness, height, length), (-width / 2, height / 2, 0), [229, 225, 218, 255]),
        ((thickness, height, length), (width / 2, height / 2, 0), [229, 225, 218, 255]),
        ((width, height, thickness), (0, height / 2, -length / 2), [236, 232, 223, 255]),
        ((width, height, thickness), (0, height / 2, length / 2), [236, 232, 223, 255]),
    ]
    scene = trimesh.Scene()
    for index, (extents, center, rgba) in enumerate(specs):
        mesh = trimesh.creation.box(extents=extents)
        mesh.apply_translation(center)
        mesh.visual.vertex_colors = rgba
        scene.add_geometry(mesh, geom_name=f"room_surface_{index}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(destination), file_type="glb")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate real COLMAP-to-room reconstruction")
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("hybrid-evaluation"))
    parser.add_argument("--quality", choices=["low_vram", "balanced", "detailed"],
                        default="low_vram")
    parser.add_argument("--cpu-sift", action="store_true",
                        help="Use CPU for COLMAP SIFT feature matching (dense MVS still requires CUDA)")
    parser.add_argument("--width", type=float, help="User-estimated room width in meters")
    parser.add_argument("--length", type=float, help="User-estimated room length in meters")
    parser.add_argument("--height", type=float, help="User-estimated room height in meters")
    parser.add_argument("--floor-id", type=int, help="User-reviewed RANSAC floor plane ID")
    parser.add_argument("--force-dense", action="store_true",
                        help="Continue dense stereo even when sparse camera quality is insufficient")
    args = parser.parse_args()
    dimensions = (args.width, args.length, args.height)
    if any(v is not None for v in dimensions) and not all(v is not None for v in dimensions):
        parser.error("Provide --width, --length and --height together")
    try:
        photos = select_photos(args.photos)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "pipeline": "colmap_global_sfm_dense_mvs_structural_room",
        "status": "started",
        "photo_count": len(photos),
        "source_photos": [p.name for p in photos],
        "note": "This evaluates a globally aligned COLMAP baseline; it does not claim DA3-to-COLMAP depth fusion.",
    }

    def save():
        (args.out / "hybrid-evaluation.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    def progress(stage: str, value: int):
        print(f"[{value:>3}%] {stage}", flush=True)

    try:
        capture, capture_dir = prepare_capture(photos, args.out)
        sparse_root = args.out / "colmap-sparse"
        progress("Estimating global camera poses with COLMAP", 2)
        sfm_result = run_sparse_reconstruction(
            capture, capture_dir, sparse_root, not args.cpu_sift, progress
        )
        report["camera_quality"] = camera_quality(sfm_result)
        registered_names = {pose["filename"] for pose in sfm_result["camera_poses"]}
        report["camera_quality"]["registered_photo_names"] = sorted(registered_names)
        report["camera_quality"]["unregistered_photo_names"] = sorted(
            frame["filename"] for frame in capture["frames"]
            if frame["filename"] not in registered_names
        )
        report["camera_quality"]["source_photo_mapping"] = {
            f"frame-{i:03d}.jpg": photo.name for i, photo in enumerate(photos)
        }
        report["sparse_model"] = str(sparse_root / "model_txt")
        save()
        if report["camera_quality"]["status"] != "pass" and not args.force_dense:
            report["status"] = "blocked_by_camera_quality"
            report["next_action"] = (
                "Inspect unregistered cameras and improve overlapping viewpoints. "
                "Use --force-dense only for debugging."
            )
            save()
            print("Sparse camera geometry failed quality gate:", flush=True)
            for issue in report["camera_quality"]["issues"]:
                print(f"  - {issue}", flush=True)
            return 2
        progress("Reconstructing stereo depth with COLMAP camera geometry", 5)
        dense_dir = args.out / "colmap-dense"
        dense = run_dense_reconstruction(sparse_root, dense_dir, args.quality, progress)
        report["dense_metrics"] = dense
        report["dense_model"] = str(dense_dir / "reconstructed-room.glb")
        # An exported mesh is not evidence that it resembles the room.
        report["status"] = "dense_geometry_generated_unverified"
        save()
        try:
            plane_report = analyze_dense_cloud(
                dense_dir / "fused.ply", args.out / "room-planes.json", progress
            )
            report["plane_count"] = len(plane_report["planes"])
            report["candidate_floor_planes"] = [
                {"id": p["id"], "support_points": p["support_points"],
                 "area_units2": p["area_units2"]} for p in plane_report["planes"]
            ]
            report["status"] = "planes_found_user_review_required"
            if all(v is not None for v in dimensions) and args.floor_id is not None:
                draft = draft_room_from_dimensions(
                    plane_report, args.width, args.length, args.height, args.floor_id
                )
                (args.out / "editable-room-proposal.json").write_text(
                    json.dumps(draft, indent=2), encoding="utf-8"
                )
                report["editable_room_proposal"] = "editable-room-proposal.json"
                export_room_shell(draft["proposal"], args.out / "editable-room-shell.glb")
                report["editable_room_shell_glb"] = "editable-room-shell.glb"
                report["status"] = "room_proposal_user_review_required"
            elif all(v is not None for v in dimensions):
                report["next_action"] = (
                    "Review room-planes.json and rerun with --floor-id to confirm "
                    "the actual floor before creating an editable room."
                )
            else:
                report["next_action"] = (
                    "Review the detected floor in room-planes.json. Supply approximate "
                    "room dimensions and --floor-id for the editable room proposal."
                )
        except Exception as exc:
            report["plane_analysis_error"] = f"{type(exc).__name__}: {exc}"
            report["next_action"] = (
                "Dense mesh exists but reliable floor/wall planes could not be derived."
            )
        save()
        print("Evaluation:", args.out / "hybrid-evaluation.json", flush=True)
        return 0
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback_tail"] = traceback.format_exc()[-2400:]
        save()
        print(report["error"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
