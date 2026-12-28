"""Geometric model consistency is independent of valid SfM point count."""
import numpy as np
import pytest

from app.neural_evals import project_to_view,compare_view_pair


def test_project_identity_camera_reproduces_observed_pixels():
    points=np.array([[15.,10.],[40.,31.],[70.,45.]])
    depths=np.array([2.,3.,5.])
    K=np.array([[100.,0,50.],[0,100.,40.],[0,0,1.]])
    E=np.column_stack([np.eye(3),np.zeros(3)])
    reconstructed,visible=project_to_view(points,depths,K,E,K,E)
    assert visible.all()
    assert np.allclose(reconstructed,points)


def test_projection_respects_world_to_camera_translation():
    K=np.array([[120.,0,50.],[0,120.,40.],[0,0,1.]])
    E=np.column_stack([np.eye(3),np.zeros(3)])
    E_right=E.copy()
    E_right[0,3]=-1.
    result,visible=project_to_view(np.array([[50.,40.]]),np.array([3.]),K,E,K,E_right)
    assert visible[0]
    assert result[0,0]==pytest.approx(10.)
    assert result[0,1]==pytest.approx(40.)


def test_no_image_features_do_not_report_fabricated_accuracy():
    im=np.zeros((120,160,3),dtype=np.uint8)
    depth=np.ones((120,160),dtype=np.float32)
    K=np.array([[150.,0,80.],[0,150.,60.],[0,0,1.]])
    E=np.column_stack([np.eye(3),np.zeros(3)])
    report=compare_view_pair(im,im,depth,K,E,K,E)
    assert report["status"]=="insufficient_features"
    assert report.get("median_reprojection_px") is None
