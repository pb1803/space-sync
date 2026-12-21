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
