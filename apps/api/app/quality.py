"""Conservative reconstruction suitability heuristics (not an accuracy score).

A geometrically valid SfM result can still cover only a small part of the room.
We warn rather than claiming a complete room or enforcing arbitrary hard failure.
"""
from __future__ import annotations


def assess_sparse_quality(input_images: int, registered_images: int, points: int) -> dict:
    if input_images <= 0:
        raise ValueError("At least one source image is required")
    fraction = registered_images / input_images
    warnings: list[str] = []
    if registered_images < 8:
        warnings.append(
            f"Only {registered_images} camera views registered. For indoor rooms, try 15–30 overlapping photographs from distinct positions."
        )
    if fraction < .7:
        warnings.append(
            f"Only {fraction:.0%} of the source images registered. Improve overlap and avoid viewpoint jumps."
        )
    if points < 3000:
        warnings.append(
            f"Only {points:,} sparse 3D points were triangulated. A full room is unlikely to reconstruct reliably from this sparse geometry."
        )
    return {
        "status": "review_needed" if warnings else "provisionally_usable",
        "registered_fraction": round(fraction, 3),
        "warnings": warnings,
        "note": (
            "These are conservative indoor-scene heuristics, not scientific accuracy "
            "thresholds. Good counts cannot guarantee correct floor, walls or mesh."
        ),
    }


def assess_dense_quality(
    fused_points: int, mesh_triangles: int,
    connected_components: int, largest_component_fraction: float,
) -> dict:
    """Conservative diagnostics: not a learned reconstruction quality metric."""
    warnings: list[str] = []
    if fused_points < 10000:
        warnings.append(
            f"Only {fused_points:,} fused 3D points. Most room surfaces may be missing."
        )
    if mesh_triangles < 4000:
        warnings.append(
            f"Only {mesh_triangles:,} mesh triangles. A detailed room is unlikely."
        )
    if connected_components >= 3 and largest_component_fraction < .75:
        warnings.append(
            "The mesh is strongly fragmented into disconnected pieces. "
            "Review camera registration and the photo overlap report."
        )
    return {
        "status": "review_needed" if warnings else "provisionally_usable",
        "warnings": warnings,
        "note": (
            "These are conservative structural signals, not image-based accuracy "
            "scores. A mathematically connected mesh may still be an incorrect room."
        ),
    }
