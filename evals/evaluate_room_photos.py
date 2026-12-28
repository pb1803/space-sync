"""Publicly reproducible *real-photograph* SIFT geometry coverage check.

Does not reconstruct a scene or compute an AI model accuracy score.
Use a folder containing images from one physical room (not unrelated photos).

PowerShell:
  python evals/evaluate_room_photos.py --images path/to/12-room-images --out evals/results/your-room.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import cv2
import numpy as np


def evaluate(paths: list[Path], max_side: int = 900) -> dict:
    sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.008)
    features=[]
    for p in paths:
        img=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        if img is None:raise ValueError(f"Cannot read photo: {p}")
        sc=min(1.,max_side/max(img.shape))
        img=cv2.resize(img,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA) if sc<1 else img
        features.append(sift.detectAndCompute(img,None))
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    links=[]
    for i,(kp_i,des_i) in enumerate(features):
        for j in range(i+1,len(features)):
            kp_j,des_j=features[j]
            if des_i is None or des_j is None:continue
            pairs=matcher.knnMatch(des_i,des_j,k=2)
            good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
            if len(good)<12:continue
            p1=np.float32([kp_i[m.queryIdx].pt for m in good])
            p2=np.float32([kp_j[m.trainIdx].pt for m in good])
            _,mask=cv2.findFundamentalMat(
                p1,p2,cv2.FM_RANSAC,2,.99,1000,
            )
            count=int(mask.sum()) if mask is not None else 0
            if count>=18:links.append({"a":i,"b":j,"inliers":count})
    parent=list(range(len(paths)))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for link in links:
        parent[find(link["a"])]=find(link["b"])
    groups={}
    for i in range(len(paths)):groups.setdefault(find(i),[]).append(i)
    isolated=[i for i in range(len(paths))
              if not any(p["a"]==i or p["b"]==i for p in links)]
    return {
        "photo_count":len(paths),
        "algorithm":"SIFT feature matches, ratio threshold 0.75, F-matrix RANSAC, >=18 inliers",
        "verified_pairs":len(links),
        "connected_groups_zero_based":list(groups.values()),
        "isolated_zero_based":isolated,
        "sift_features_per_photo":[len(k) for k,_ in features],
        "note":"Matching evidence, NOT successful SfM, depth accuracy or reconstruction quality.",
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("evals/results/photo-matches.json"))
    args=p.parse_args()
    files=sorted(f for f in args.images.iterdir()
                 if f.suffix.lower() in (".jpg",".jpeg",".png",".webp")
                 and not f.stem.endswith("-preview"))
    if not 2<=len(files)<=30:p.error("Supply 2–30 photos of one actual room")
    result=evaluate(files)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
