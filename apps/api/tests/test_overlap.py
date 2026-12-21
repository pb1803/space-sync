"""Photo-overlap diagnostics require geometric links, not just sharpness."""
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from app import main, overlap

client=TestClient(main.app)


def _write_gray(path: Path, arr: np.ndarray):
    assert cv2.imwrite(str(path), arr)


def test_blank_images_report_no_geometric_links(tmp_path):
    for i in range(3):
        _write_gray(tmp_path/f"frame-{i:03d}.jpg",
                    np.full((350,500), 80 + 15*i, dtype=np.uint8))
    r=overlap.assess_capture_overlap(sorted(tmp_path.glob("*.jpg")))
    assert r["status"]=="review_needed"
    assert r["largest_group_size"]==1
    assert r["isolated"]==[0,1,2]
    assert len(r["recommendations"])>0


def test_single_image_reports_monocular_mode(tmp_path):
    p=tmp_path/"one.jpg"
    _write_gray(p, np.full((300,300), 100, dtype=np.uint8))
    r=overlap.assess_capture_overlap([p])
    assert r["status"]=="single_view"
    assert "2.5D" in r["recommendations"][0]


def test_image_pairs_with_texture_and_shift_generate_links(tmp_path):
    rng=np.random.default_rng(19)
    base=rng.integers(20,240,(500,700),dtype=np.uint8)
    for i in range(3):
        image=np.roll(base, i*8,axis=1)
        _write_gray(tmp_path/f"frame-{i:03d}.jpg",image)
    result=overlap.assess_capture_overlap(sorted(tmp_path.glob("*.jpg")))
    assert result["verified_links"]>=1
    assert result["largest_group_size"]>=2
    assert max(result["feature_counts"])>=100
    assert "heuristic" in result["note"].lower()
