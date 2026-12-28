"""Lightweight geometric overlap preflight for room photo sets.

A sharp photo is not enough for multi-view reconstruction. This heuristic graph
identifies images that share RANSAC-verified SIFT correspondences. Links can arise
from pure rotation or planar texture, so this does NOT certify usable camera
baseline or guarantee COLMAP registration.
"""
from __future__ import annotations

from pathlib import Path
import json
import cv2
import numpy as np

from .capture import CaptureError


def _load_features(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise CaptureError(f"Cannot inspect frame: {path.name}")
    h, w = img.shape
    if max(h, w) > 900:
        f = 900 / max(h, w)
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    detector = cv2.SIFT_create(nfeatures=3500, contrastThreshold=.008)
    keys, des = detector.detectAndCompute(img, None)
    return keys, des


def _inliers(a, b, bf) -> tuple[int, int]:
    ak, ad = a
    bk, bd = b
    if ad is None or bd is None or len(ak) < 12 or len(bk) < 12:
        return 0, 0
    matches = bf.knnMatch(ad, bd, k=2)
    good = [pair[0] for pair in matches
            if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance]
    if len(good) < 12:
        return len(good), 0
    p1 = np.float32([ak[m.queryIdx].pt for m in good])
    p2 = np.float32([bk[m.trainIdx].pt for m in good])
    try:
        _, mask = cv2.findFundamentalMat(
            p1, p2, cv2.FM_RANSAC, ransacReprojThreshold=2.0,
            confidence=.99, maxIters=1000,
        )
    except cv2.error:
        return len(good), 0
    return len(good), int(np.count_nonzero(mask)) if mask is not None else 0


def assess_capture_overlap(frame_paths: list[Path]) -> dict:
    n = len(frame_paths)
    if n < 2:
        return {
            "status": "single_view", "frame_count": n, "links": [],
            "isolated": [], "connected_components": n,
            "recommendations": [
                "One photo can create a relative-depth 2.5D preview. True multi-view 3D needs overlapping camera positions."
            ],
            "note": "Geometric overlap is a heuristic, not SfM registration or metric depth.",
        }
    if n > 30:
        raise CaptureError("Photo overlap report supports up to 30 frames")
    features = [_load_features(path) for path in frame_paths]
    connections: list[set[int]] = [set() for _ in range(n)]
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    links = []
    for i in range(n):
        for j in range(i+1, n):
            raw, inliers = _inliers(features[i], features[j], bf)
            if inliers >= 18:
                connections[i].add(j)
                connections[j].add(i)
                links.append({"a": i, "b": j, "geometric_inliers": inliers,
                              "ratio_matches": raw})
    seen: set[int] = set()
    components: list[list[int]] = []
    for i in range(n):
        if i in seen:
            continue
        comp = []
        stack = [i]
        seen.add(i)
        while stack:
            node = stack.pop()
            comp.append(node)
            for neighbor in connections[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(sorted(comp))
    isolated = [i for i in range(n) if not connections[i]]
    largest = max((len(group) for group in components), default=0)
    warnings = []
    if isolated:
        warnings.append(
            f"{len(isolated)} image(s) have no geometrically verified links. "
            "Take intermediate photos sharing features with their neighbors."
        )
    if largest < n:
        warnings.append(
            f"The largest verified overlap group connects {largest} of {n} views. "
            "A full-room SfM result is unlikely until the disconnected areas are linked."
        )
    low_features = [i for i, (keys, _) in enumerate(features) if len(keys) < 80]
    if low_features:
        warnings.append(
            "Some frames contain very few distinct features. Include doorframes, "
            "artwork, furniture edges, and corners rather than blank walls."
        )
    return {
        "status": "review_needed" if warnings else "connected_candidate",
        "frame_count": n,
        "feature_counts": [len(keys) for keys, _ in features],
        "verified_links": len(links),
        "links": links,
        "isolated": isolated,
        "groups": components,
        "largest_group_size": largest,
        "connected_components": len(components),
        "recommendations": warnings,
        "note": (
            "SIFT+fundamental-matrix links are a heuristic for shared visual geometry. "
            "Even a connected graph can represent camera rotation without translation; "
            "COLMAP registration and true mesh quality must still be validated."
        ),
    }


def cached_overlap(capture: dict, root: Path) -> dict:
    folder = root / capture["id"]
    output = folder / "overlap-report.json"
    if output.is_file():
        return json.loads(output.read_text(encoding="utf-8"))
    paths = [folder / frame["filename"] for frame in capture["frames"]]
    result = assess_capture_overlap(paths)
    output.write_text(json.dumps(result), encoding="utf-8")
    return result
