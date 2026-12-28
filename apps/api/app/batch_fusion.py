"""Globally align small overlapping DA3 batches for 10–12 photo rooms.

DA3's depth and camera poses can be arbitrarily rotated, translated and
scaled in each inference. The same overlapping input photographs provide
pixel-aligned 3D correspondences across adjacent batches. Estimate a robust
Sim(3), *reject* inconsistent batches instead of concatenating unrelated
coordinate systems, and preserve one copy of each observed viewpoint.

The result remains estimated geometry, not a metrically verified floor plan.
"""
from __future__ import annotations

import numpy as np


class AlignmentError(ValueError):
    pass


def overlapping_batches(count: int, batch_size: int = 4, overlap: int = 2) -> list[list[int]]:
    if count < 1 or batch_size < 3 or not 1 <= overlap < batch_size:
        raise ValueError("Invalid batch or overlap configuration")
    batches = []
    step = batch_size - overlap
    for start in range(0, count, step):
        indices = list(range(start, min(start + batch_size, count)))
        if batches and len(indices) <= overlap:
            break
        batches.append(indices)
        if indices[-1] == count - 1:
            break
    return batches


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit target ~= scale * source @ rotation + translation.

    Row-vector Umeyama fit with no reflections.
    """
    a = np.asarray(source, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or b.shape != a.shape or len(a) < 4:
        raise AlignmentError("At least four paired 3D points are required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AlignmentError("3D alignment points contain invalid values")
    am, bm = a.mean(0), b.mean(0)
    a0, b0 = a-am, b-bm
    variance = np.sum(a0*a0) / len(a)
    if variance < 1e-10:
        raise AlignmentError("Overlapping 3D points lack spatial diversity")
    U, singular, Vt = np.linalg.svd((a0.T @ b0) / len(a))
    diag = np.eye(3)
    diag[-1,-1] = 1 if np.linalg.det(U @ Vt) > 0 else -1
    R = U @ diag @ Vt
    scale = float(np.sum(singular * np.diag(diag)) / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise AlignmentError("Could not estimate a positive 3D scale")
    translation = bm - scale * am @ R
    return scale, R, translation


def transform(points: np.ndarray, transform_data: tuple[float,np.ndarray,np.ndarray]) -> np.ndarray:
    scale,R,t = transform_data
    return (np.asarray(points) @ R * scale + t).astype(np.float32)


def robust_similarity(
    source: np.ndarray,
    target: np.ndarray,
    max_relative_rmse: float = .16,
    seed: int = 73,
) -> tuple[tuple[float,np.ndarray,np.ndarray], dict]:
    """RANSAC + refit of aligned predicted points from shared photo pixels.

    Relative error is normalized by target XYZ's robust 3D spread; scene
    reconstruction does not acquire metric accuracy from this operation.
    """
    a = np.asarray(source, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if len(a) < 40 or b.shape != a.shape:
        raise AlignmentError("Need at least 40 corresponding observed points")
    rng = np.random.default_rng(seed)
    center = np.median(b, axis=0)
    radii = np.linalg.norm(b-center,axis=1)
    span = max(float(np.quantile(radii,.85)),1e-5)
    threshold = span*.065
    best = np.zeros(len(a), dtype=bool)
    # 4 points per trial, sampled only from true overlapping frames.
    for _ in range(90):
        ix = rng.choice(len(a),size=4,replace=False)
        try:
            fit = similarity(a[ix],b[ix])
        except (AlignmentError, np.linalg.LinAlgError):
            continue
        errors = np.linalg.norm(transform(a,fit)-b,axis=1)
        inliers = errors < threshold
        if int(inliers.sum()) > int(best.sum()):
            best = inliers
    if best.sum() < max(30,int(len(a)*.23)):
        raise AlignmentError(
            "Adjacent image batches cannot be reliably aligned. "
            "Check camera movement and capture more overlapping photos."
        )
    fit = similarity(a[best],b[best])
    errors = np.linalg.norm(transform(a[best],fit)-b[best],axis=1)
    relative_rmse = float(np.sqrt(np.mean(errors**2)) / span)
    if relative_rmse > max_relative_rmse:
        raise AlignmentError(
            f"Predicted batches disagree (relative alignment RMSE {relative_rmse:.3f}). "
            "Cannot reliably merge this room; retake more connected photographs."
        )
    return fit, {
        "relative_alignment_rmse":round(relative_rmse,4),
        "inlier_fraction":round(float(best.mean()),3),
        "matched_points":int(best.sum()),
        "scale_between_batches":round(float(fit[0]),4),
        "note":"Pose agreement is estimated; not a measured physical accuracy metric.",
    }


def align_batch(
    new_views: dict[int,np.ndarray],
    previous_views: dict[int,np.ndarray],
    max_pairs: int = 2400,
) -> tuple[dict[int,np.ndarray],dict]:
    shared = sorted(set(new_views)&set(previous_views))
    if len(shared) < 2:
        raise AlignmentError("Two overlapping photos are needed to join neural batches")
    sources,targets = [],[]
    for i in shared:
        a = np.asarray(new_views[i])
        b = np.asarray(previous_views[i])
        if a.shape != b.shape or a.ndim != 2 or a.shape[1]!=3:
            raise AlignmentError("Overlapping predictions use incompatible image grids")
        picks = np.linspace(0,len(a)-1,min(len(a),max(100,max_pairs//len(shared))),dtype=np.int64)
        valid = np.isfinite(a[picks]).all(axis=1)&np.isfinite(b[picks]).all(axis=1)
        sources.append(a[picks][valid])
        targets.append(b[picks][valid])
    aligned,stats = robust_similarity(np.concatenate(sources),np.concatenate(targets))
    return {index:transform(points,aligned) for index,points in new_views.items()},stats
