"""Phase 4: local COLMAP Structure-from-Motion orchestration and sparse-model parsing.

Requires a separately installed COLMAP executable. No simulated reconstruction
is returned when COLMAP is unavailable or cannot register cameras.
"""
from __future__ import annotations

import json
import math
import os
import random
import sqlite3
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Callable

from .quality import assess_sparse_quality

import cv2
import numpy as np

MAX_PREVIEW_POINTS = 18000
STAGE_TIMEOUT_SECONDS = 1800


class ReconstructionError(RuntimeError):
    """A meaningful error suitable for showing in the local client."""


def find_colmap() -> str | None:
    configured = os.environ.get("SPACE_SYNC_COLMAP_BIN", "colmap")
    executable = shutil.which(configured)
    if executable:
        return executable
    path = Path(configured)
    return str(path.resolve()) if path.is_file() else None


def camera_center(quaternion: list[float], translation: list[float]) -> list[float]:
    """COLMAP uses world-to-camera Hamilton quaternions: C = -(R.T @ t)."""
    q = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ReconstructionError("Invalid zero-length camera quaternion")
    w, x, y, z = q / norm
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    center = -rotation.T @ np.asarray(translation, dtype=np.float64)
    return [round(float(value), 7) for value in center]


def parse_cameras(path: Path) -> dict[int, dict]:
    cameras: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 5:
            raise ReconstructionError("Malformed COLMAP cameras.txt")
        camera_id = int(fields[0])
        cameras[camera_id] = {
            "model": fields[1],
            "width": int(fields[2]),
            "height": int(fields[3]),
            "parameters": [float(x) for x in fields[4:]],
        }
    return cameras


def parse_registered_images(path: Path, cameras: dict[int, dict]) -> list[dict]:
    """COLMAP image metadata and 2D observations alternate, even if empty."""
    lines = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    while lines and not lines[0]:
        lines.pop(0)
    if len(lines) % 2:
        raise ReconstructionError("Malformed COLMAP images.txt: expected two lines per image")
    registered: list[dict] = []
    for index in range(0, len(lines), 2):
        fields = lines[index].split(maxsplit=9)
        if len(fields) != 10:
            raise ReconstructionError("Malformed COLMAP image pose")
        rotation = [float(v) for v in fields[1:5]]
        translation = [float(v) for v in fields[5:8]]
        camera_id = int(fields[8])
        registered.append({
            "image_id": int(fields[0]),
            "filename": Path(fields[9]).name,
            "camera_id": camera_id,
            "intrinsics": cameras.get(camera_id),
            "rotation_quaternion_wxyz": rotation,
            "translation_world_to_camera": translation,
            "center": camera_center(rotation, translation),
        })
    return registered


def parse_sparse_points(path: Path, max_points: int = MAX_PREVIEW_POINTS) -> dict:
    """Stream all sparse points, keeping a bounded deterministic display sample."""
    sample: list[list[float | int]] = []
    errors: list[float] = []
    count = 0
    randomizer = random.Random(13)
    for line in path.open("r", encoding="utf-8"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        xyz = [float(value) for value in parts[1:4]]
        if not all(math.isfinite(value) for value in xyz):
            continue
        rgb = [int(v) for v in parts[4:7]]
        if any(v < 0 or v > 255 for v in rgb):
            continue
        error = float(parts[7])
        count += 1
        if math.isfinite(error) and len(errors) < 250000:
            errors.append(error)
        item: list[float | int] = [*xyz, *rgb]
        if len(sample) < max_points:
            sample.append(item)
        else:
            position = randomizer.randrange(count)
            if position < max_points:
                sample[position] = item
    return {
        "total_points": count,
        "preview_points": sample,
        "mean_reprojection_error_pixels": round(statistics.mean(errors), 3) if errors else None,
    }


def pairwise_feature_diagnostics(image_dir: Path) -> list[dict]:
    """Simple ORB overlap hints; COLMAP performs the actual SIFT matching."""
    detector = cv2.ORB_create(nfeatures=1800)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    images = sorted(image_dir.glob("*.jpg"))
    previous = None
    diagnostics = []
    for image in images:
        frame = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise ReconstructionError(f"Cannot read preprocessed frame {image.name}")
        keypoints, descriptors = detector.detectAndCompute(frame, None)
        if previous is not None:
            old_name, old_descriptors, old_count = previous
            good = 0
            if old_descriptors is not None and descriptors is not None:
                for pair in matcher.knnMatch(old_descriptors, descriptors, k=2):
                    if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                        good += 1
            diagnostics.append({
                "from": old_name,
                "to": image.name,
                "orb_ratio_matches": good,
                "features_a": old_count,
                "features_b": len(keypoints),
            })
        previous = (image.name, descriptors, len(keypoints))
    return diagnostics



def colmap_match_statistics(database_path: Path) -> dict:
    """Read actual geometrically verified SIFT matching counts from COLMAP DB."""
    try:
        with sqlite3.connect(database_path) as db:
            row = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(rows), 0) "
                "FROM two_view_geometries WHERE rows >= 15"
            ).fetchone()
            total_features = db.execute(
                "SELECT COALESCE(SUM(rows), 0) FROM keypoints"
            ).fetchone()[0]
        return {
            "verified_image_pairs": int(row[0]),
            "verified_correspondences": int(row[1]),
            "sift_keypoints": int(total_features),
        }
    except sqlite3.Error:
        # Old COLMAP versions may expose different database metadata.
        return {"verified_image_pairs": None, "verified_correspondences": None, "sift_keypoints": None}


def write_sparse_ply(points_txt: Path, path: Path, total_points: int) -> None:
    """Export genuine sparse XYZ/RGB observations in a portable ASCII PLY."""
    with path.open("w", encoding="utf-8") as target:
        target.write(
            "ply\nformat ascii 1.0\n"
            "comment Sparse COLMAP feature points; arbitrary scale and orientation\n"
            f"element vertex {total_points}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for line in points_txt.open("r", encoding="utf-8"):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 8:
                continue
            values = [float(v) for v in fields[1:4]]
            if not all(math.isfinite(v) for v in values):
                continue
            rgb = [int(v) for v in fields[4:7]]
            if any(v < 0 or v > 255 for v in rgb):
                continue
            target.write(" ".join([*fields[1:4], *fields[4:7]]) + "\n")


def option_for_gpu(executable: str, command: str, use_gpu: bool) -> list[str]:
    """Support the new and legacy COLMAP GPU option names."""
    try:
        help_result = subprocess.run(
            [executable, command, "--help"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReconstructionError(f"Unable to inspect COLMAP {command} options: {exc}") from exc
    output = help_result.stdout + help_result.stderr
    if help_result.returncode != 0:
        raise ReconstructionError(f"COLMAP {command} --help failed: {output[-500:]}")
    candidates = (
        ["--FeatureExtraction.use_gpu", "--SiftExtraction.use_gpu"]
        if command == "feature_extractor"
        else ["--FeatureMatching.use_gpu", "--SiftMatching.use_gpu"]
    )
    for option in candidates:
        if option in output:
            return [option, "1" if use_gpu else "0"]
    if not use_gpu:
        raise ReconstructionError(f"Cannot safely configure CPU mode for COLMAP {command}")
    return []  # GPU is COLMAP's default when the executable exposes no flag.


def compatible_extra_options(
    executable: str, command: str, options: list[tuple[list[str], str]],
) -> list[str]:
    """Use documented optional SIFT settings only if COLMAP exposes them.

    COLMAP 4.x and legacy builds use different option prefixes. A missing
    optional flag must not make all scans fail. GPU mode remains validated
    separately by option_for_gpu.
    """
    try:
        result = subprocess.run(
            [executable, command, "--help"], capture_output=True,
            text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    available = result.stdout + result.stderr
    extra: list[str] = []
    for names, value in options:
        match = next((name for name in names if name in available), None)
        if match is not None:
            extra.extend([match, value])
    return extra


def capture_uses_single_camera(capture: dict) -> bool:
    """Share intrinsics only when views use the same image orientation.

    Mixed portrait and landscape exports must not be forced to share one
    width/height camera model.
    """
    if capture.get("source_type") == "video":
        return True
    frames = capture.get("frames", [])
    if not frames or any("width" not in f or "height" not in f for f in frames):
        return False
    return len({frame["width"] > frame["height"] for frame in frames}) == 1


def execute_colmap(executable: str, command: str, args: list[str]) -> None:
    try:
        result = subprocess.run(
            [executable, command, *args], capture_output=True, text=True,
            timeout=STAGE_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ReconstructionError(f"COLMAP {command} exceeded its 30-minute stage limit") from exc
    except OSError as exc:
        raise ReconstructionError(f"Cannot run COLMAP {command}: {exc}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout)[-1200:].strip()
        raise ReconstructionError(f"COLMAP {command} failed (exit {result.returncode}): {tail}")


def run_sparse_reconstruction(
    capture: dict,
    capture_dir: Path,
    output_dir: Path,
    use_gpu: bool,
    progress: Callable[[str, int], None],
) -> dict:
    executable = find_colmap()
    if executable is None:
        raise ReconstructionError(
            "COLMAP is not installed or not on PATH. Set SPACE_SYNC_COLMAP_BIN to the colmap executable."
        )
    frame_names = [frame["filename"] for frame in capture.get("frames", [])]
    if not 3 <= len(frame_names) <= 30:
        raise ReconstructionError("At least 3 preprocessed frames are required (8-25 recommended)")
    if len(set(frame_names)) != len(frame_names):
        raise ReconstructionError("Capture contains duplicate frame filenames")

    images = output_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    for name in frame_names:
        if Path(name).name != name or not name.endswith(".jpg"):
            raise ReconstructionError("Unsafe or unsupported frame filename")
        original = capture_dir / name
        if not original.is_file():
            raise ReconstructionError(f"Preprocessed frame is missing: {name}")
        shutil.copyfile(original, images / name)

    progress("Checking frame overlap", 10)
    diagnostic = pairwise_feature_diagnostics(images)
    progress("Extracting SIFT image features", 20)

    database = output_dir / "database.db"
    sparse_root = output_dir / "sparse"
    sparse_root.mkdir(exist_ok=True)
    extractor_args = [
        "--database_path", str(database),
        "--image_path", str(images),
        "--ImageReader.camera_model", "SIMPLE_RADIAL",
        "--ImageReader.single_camera", "1" if capture_uses_single_camera(capture) else "0",
        *compatible_extra_options(executable, "feature_extractor", [
            (["--FeatureExtraction.max_image_size", "--SiftExtraction.max_image_size"], "2600"),
            (["--SiftExtraction.max_num_features"], "16384"),
            (["--SiftExtraction.peak_threshold"], "0.004"),
        ]),
        *option_for_gpu(executable, "feature_extractor", use_gpu),
    ]
    execute_colmap(executable, "feature_extractor", extractor_args)
    progress("Matching photo features", 42)
    execute_colmap(executable, "exhaustive_matcher", [
        "--database_path", str(database),
        *compatible_extra_options(executable, "exhaustive_matcher", [
            (["--FeatureMatching.guided_matching", "--SiftMatching.guided_matching"], "1"),
        ]),
        *option_for_gpu(executable, "exhaustive_matcher", use_gpu),
    ])
    match_metrics = colmap_match_statistics(database)
    progress("Estimating camera poses / triangulating sparse points", 65)
    execute_colmap(executable, "mapper", [
        "--database_path", str(database),
        "--image_path", str(images),
        "--output_path", str(sparse_root),
    ])
    models = [p for p in sparse_root.iterdir() if p.is_dir() and (p / "images.bin").is_file()]
    if not models:
        raise ReconstructionError(
            "COLMAP could not register any camera poses. Use more overlapping, sharp photos with camera movement."
        )
    # Multiple disconnected reconstructions can exist; choose the largest
    # registered-image model rather than merging incompatible coordinates.
    models.sort(key=lambda p: (p / "images.bin").stat().st_size, reverse=True)
    text_model = output_dir / "model_txt"
    text_model.mkdir(exist_ok=True)
    progress("Exporting sparse model", 84)
    execute_colmap(executable, "model_converter", [
        "--input_path", str(models[0]),
        "--output_path", str(text_model),
        "--output_type", "TXT",
    ])
    cameras = parse_cameras(text_model / "cameras.txt")
    poses = parse_registered_images(text_model / "images.txt", cameras)
    sparse = parse_sparse_points(text_model / "points3D.txt")
    if len(poses) < 2 or sparse["total_points"] < 10:
        raise ReconstructionError("COLMAP did not generate a usable sparse reconstruction")
    write_sparse_ply(text_model / "points3D.txt", output_dir / "sparse.ply", sparse["total_points"])

    result = {
        "registered_images": len(poses),
        "selected_sparse_model": models[0].name,
        "input_images": len(frame_names),
        "registration_fraction": round(len(poses) / len(frame_names), 3),
        "quality": assess_sparse_quality(len(frame_names), len(poses), sparse["total_points"]),
        "camera_count": len(cameras),
        "sparse_points": sparse["total_points"],
        "mean_reprojection_error_pixels": sparse["mean_reprojection_error_pixels"],
        "matched_pairs_diagnostic": diagnostic,
        "colmap_matching": match_metrics,
        "camera_poses": poses,
        "note": "Sparse reconstruction only. Scale and room orientation are arbitrary; dimensions are not yet calibrated.",
    }
    cloud = {
        "points": sparse["preview_points"],
        "cameras": poses,
        "total_points": sparse["total_points"],
        "note": "COLMAP world coordinates, unscaled; these are sparse feature points, not room surfaces.",
    }
    (output_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (output_dir / "cloud.json").write_text(json.dumps(cloud), encoding="utf-8")
    progress("Sparse reconstruction complete", 100)
    return result
