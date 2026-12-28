"""Photographic consistency checks for estimated DA3 room geometry.

SIFT/RANSAC finds corresponding pixels between observed room photographs.
Predicted depth + camera poses reproject a matched pixel into the other image.
The observed error distribution is a model consistency metric (pixels), NOT
measured physical room accuracy or a ground-truth surface distance.
"""
from __future__ import annotations

import cv2
import numpy as np


def project_to_view(
    points_uv: np.ndarray,
    depths: np.ndarray,
    K_source: np.ndarray,
    E_source: np.ndarray,
    K_target: np.ndarray,
    E_target: np.ndarray,
) -> tuple[np.ndarray,np.ndarray]:
    uv=np.asarray(points_uv,dtype=np.float64)
    z=np.asarray(depths,dtype=np.float64)
    Ks=np.asarray(K_source,dtype=np.float64)
    Kt=np.asarray(K_target,dtype=np.float64)
    Es=np.asarray(E_source,dtype=np.float64)[:3,:]
    Et=np.asarray(E_target,dtype=np.float64)[:3,:]
    if uv.ndim!=2 or uv.shape[1]!=2 or z.shape!=(len(uv),):
        raise ValueError("Invalid 2D-to-3D observation dimensions")
    cam=np.column_stack([
        (uv[:,0]-Ks[0,2])*z/Ks[0,0],
        (uv[:,1]-Ks[1,2])*z/Ks[1,1],
        z,
    ])
    world=(cam-Es[:3,3])@Es[:3,:3]
    dst=world@Et[:3,:3].T+Et[:3,3]
    visible=dst[:,2]>1e-5
    safe_z=np.where(visible,dst[:,2],1.)
    projected=np.column_stack([
        Kt[0,0]*dst[:,0]/safe_z+Kt[0,2],
        Kt[1,1]*dst[:,1]/safe_z+Kt[1,2],
    ])
    return projected,visible


def compare_view_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    depth_a: np.ndarray,
    K_a: np.ndarray,
    E_a: np.ndarray,
    K_b: np.ndarray,
    E_b: np.ndarray,
) -> dict:
    gray_a=cv2.cvtColor(np.asarray(image_a,dtype=np.uint8),cv2.COLOR_RGB2GRAY)
    gray_b=cv2.cvtColor(np.asarray(image_b,dtype=np.uint8),cv2.COLOR_RGB2GRAY)
    da=np.asarray(depth_a,dtype=np.float32)
    if da.shape!=gray_a.shape or gray_a.shape!=gray_b.shape:
        return {"status":"incompatible_resolution","matches":0}
    detector=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.009)
    ka,desc_a=detector.detectAndCompute(gray_a,None)
    kb,desc_b=detector.detectAndCompute(gray_b,None)
    if desc_a is None or desc_b is None:
        return {"status":"insufficient_features","matches":0}
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    raw=matcher.knnMatch(desc_a,desc_b,k=2)
    good=[a for pair in raw if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
    if len(good)<12:
        return {"status":"insufficient_matches","matches":len(good)}
    from_a=np.float32([ka[m.queryIdx].pt for m in good])
    to_b=np.float32([kb[m.trainIdx].pt for m in good])
    _,mask=cv2.findFundamentalMat(from_a,to_b,cv2.FM_RANSAC,2.,.99,1000)
    if mask is None or int(mask.sum())<12:
        return {"status":"insufficient_geometric_inliers","matches":0}
    good_mask=mask.ravel().astype(bool)
    source=from_a[good_mask]
    target=to_b[good_mask]
    h,w=da.shape
    xi=np.clip(np.rint(source[:,0]).astype(int),0,w-1)
    yi=np.clip(np.rint(source[:,1]).astype(int),0,h-1)
    z=da[yi,xi]
    projected,visible=project_to_view(source,z,K_a,E_a,K_b,E_b)
    valid=visible&np.isfinite(z)&(z>0)&np.isfinite(projected).all(axis=1)
    valid&=(projected[:,0]>=0)&(projected[:,0]<w)
    valid&=(projected[:,1]>=0)&(projected[:,1]<h)
    if valid.sum()<10:
        return {"status":"not_enough_projectable_points","matches":int(valid.sum())}
    errors=np.linalg.norm(projected[valid]-target[valid],axis=1)
    return {
        "status":"measured",
        "matches":int(len(errors)),
        "median_reprojection_px":round(float(np.median(errors)),2),
        "p90_reprojection_px":round(float(np.percentile(errors,90)),2),
        "mean_reprojection_px":round(float(np.mean(errors)),2),
        "note":"Correspondence-based depth/pose consistency only, not 3D ground-truth accuracy.",
    }


def evaluate_batch(prediction) -> dict:
    depth=np.asarray(prediction.depth)
    images=np.asarray(prediction.processed_images)
    intrinsics=np.asarray(prediction.intrinsics)
    extrinsics=np.asarray(prediction.extrinsics)
    if depth.ndim!=3 or len(depth)<2:
        return {"status":"single_photo","pairs":[],"median_reprojection_px":None}
    results=[]
    # Consecutive images are tested; additional verified pair tests would cost
    # O(N²) SIFT matches and are not needed for a fast local quality signal.
    for i in range(len(depth)-1):
        result=compare_view_pair(
            images[i],images[i+1],depth[i],
            intrinsics[i],extrinsics[i],intrinsics[i+1],extrinsics[i+1],
        )
        result["source_view"]=i
        result["target_view"]=i+1
        results.append(result)
    values=[r["median_reprojection_px"] for r in results if r["status"]=="measured"]
    return {
        "status":"measured" if values else "insufficient_matches",
        "pairs":results,
        "median_reprojection_px":round(float(np.median(values)),2) if values else None,
        "measured_pair_count":len(values),
        "note":"No ground-truth room dimensions or geometry are used; this is only image reprojection consistency.",
    }
