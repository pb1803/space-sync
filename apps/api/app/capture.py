"""Local photo/video preprocessing. No 3D reconstruction is claimed at this stage."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_TYPES = {".mp4", ".mov", ".webm"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_VIDEO_BYTES = 150 * 1024 * 1024
MAX_TOTAL_BYTES = 160 * 1024 * 1024
MAX_FILES = 30
MAX_FRAMES = 24


class CaptureError(ValueError):
    pass


def is_signature_valid(path: Path, suffix: str) -> bool:
    with path.open("rb") as stream:
        header = stream.read(16)
    if suffix in {".jpg", ".jpeg"}:
        return header.startswith(bytes.fromhex("ffd8ff"))
    if suffix == ".png":
        return header.startswith(bytes.fromhex("89504e470d0a1a0a"))
    if suffix == ".webp":
        return header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    if suffix in {".mp4", ".mov"}:
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if suffix == ".webm":
        return header.startswith(bytes.fromhex("1a45dfa3"))
    return False


def _prepare_frame(frame: np.ndarray, folder: Path, name: str, timestamp: float | None = None) -> dict:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise CaptureError("Unsupported or unreadable image")
    height, width = frame.shape[:2]
    if min(height, width) < 240 or max(height, width) > 12000:
        raise CaptureError("Image resolution must be between 240 and 12000 pixels per dimension")
    # Keep finer features for SIFT and multi-view geometry; gallery previews are
    # separate files. The original upload remains stored unchanged.
    reconstruction_scale = min(1.0, 2560 / max(height, width))
    reconstruction_frame = (
        cv2.resize(frame, (round(width * reconstruction_scale), round(height * reconstruction_scale)),
                   interpolation=cv2.INTER_AREA)
        if reconstruction_scale < 1 else frame
    )
    gray = cv2.cvtColor(reconstruction_frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    warnings = []
    if sharpness < 55:
        warnings.append("Possibly blurry; capture with less motion")
    if brightness < 45:
        warnings.append("Too dark; increase lighting")
    if brightness > 220:
        warnings.append("Possibly overexposed; reduce glare")
    # SFM input and gallery preview intentionally have different resolutions.
    reconstruction_filename = name + ".jpg"
    if not cv2.imwrite(str(folder / reconstruction_filename), reconstruction_frame,
                       [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise CaptureError("Unable to save reconstruction frame")
    preview_filename = name + "-preview.jpg"
    preview_scale = min(1.0, 960 / max(reconstruction_frame.shape[:2]))
    preview = (
        cv2.resize(reconstruction_frame,
                   (round(reconstruction_frame.shape[1] * preview_scale),
                    round(reconstruction_frame.shape[0] * preview_scale)),
                   interpolation=cv2.INTER_AREA)
        if preview_scale < 1 else reconstruction_frame
    )
    if not cv2.imwrite(str(folder / preview_filename), preview,
                       [cv2.IMWRITE_JPEG_QUALITY, 80]):
        raise CaptureError("Unable to save frame gallery preview")

    return {
        "filename": reconstruction_filename,
        "preview_filename": preview_filename,
        "width": int(width),
        "height": int(height),
        "sharpness": round(sharpness, 1),
        "brightness": round(brightness, 1),
        "warnings": warnings,
        "timestamp_seconds": timestamp,
    }


def process_image(path: Path, folder: Path, name: str) -> dict:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return _prepare_frame(frame, folder, name)


def process_video(path: Path, folder: Path) -> list[dict]:
    reader = cv2.VideoCapture(str(path))
    if not reader.isOpened():
        raise CaptureError("Video could not be opened (unsupported codec or damaged file)")
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        count = reader.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(fps) or fps <= 0 or not np.isfinite(count) or count <= 0:
            raise CaptureError("Unable to determine video duration; use a standard MP4 file")
        duration = count / fps
        if duration > 600:
            raise CaptureError("Videos must be 10 minutes or shorter")
        # At most 24 evenly spaced frames; avoid retaining dozens of near-identical frames.
        take = max(1, min(MAX_FRAMES, int(duration / 1.5) + 1))
        frame_indices = np.linspace(0, int(count) - 1, take, dtype=int)
        frames: list[dict] = []
        for i, frame_index in enumerate(frame_indices):
            reader.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = reader.read()
            if not ok:
                continue
            frames.append(_prepare_frame(frame, folder, f"frame-{i:03d}", round(int(frame_index) / fps, 2)))
        if not frames:
            raise CaptureError("No readable video frames were found")
        return frames
    finally:
        reader.release()
