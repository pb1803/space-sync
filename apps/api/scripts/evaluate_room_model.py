"""End-to-end local 10–12-photo reconstruction and measured evaluation.

The uploaded room images remain local. First call may download the official
pretrained DA3 Small weights. No synthetic geometry is substituted if inference
fails. This script is intentionally independent of the web UI.

From apps/api:
  .\.venv\Scripts\python.exe scripts/evaluate_room_model.py ^
    --photos uploads/<capture-id> --out room-evaluation
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
from pathlib import Path
import json
import platform
import sys
import traceback

from app.neural_geometry import generate_neural_scene, MAX_INTERACTIVE_VIEWS


def find_photos(root:Path)->list[Path]:
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")
    images=sorted(x for x in root.iterdir()
                  if x.suffix.lower() in (".jpg",".jpeg",".png",".webp")
                  and not x.stem.endswith("-preview") and not x.stem.startswith("original-"))
    if not 2<=len(images)<=MAX_INTERACTIVE_VIEWS:
        raise ValueError(f"Expected 2–{MAX_INTERACTIVE_VIEWS} photographs; got {len(images)}")
    return images


def main():
    parser=argparse.ArgumentParser(description="Evaluate real photo-to-room 3D generation")
    parser.add_argument("--photos",type=Path,required=True,help="Same-room photographs directory")
    parser.add_argument("--out",type=Path,default=Path("room-evaluation"))
    parser.add_argument("--model",choices=["small","base"],default="small")
    parser.add_argument("--resolution",type=int,choices=[336,392,448],default=336)
    args=parser.parse_args()
    try:
        photos=find_photos(args.photos)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True,exist_ok=True)
    report={
        "time_utc":datetime.now(timezone.utc).isoformat(),
        "dataset_type":"real_user_photographs",
        "source_photos":len(photos),
        "photo_filenames":[p.name for p in photos],
        "platform":platform.platform(),
        "python":sys.version.split()[0],
        "model":args.model,
        "resolution":args.resolution,
        "status":"started",
        "note":"Reprojection is an indirect consistency metric; no ground-truth room accuracy inferred.",
    }
    try:
        import torch
        report["pytorch"]=torch.__version__
        report["cuda_available"]=torch.cuda.is_available()
        report["gpu_name"]=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        print(f"Running real DA3 {args.model} on {len(photos)} photos; GPU: {report['gpu_name'] or 'CPU'}",flush=True)
        result=generate_neural_scene(
            photos,args.out,args.model,args.resolution,
            lambda name,n:print(f"[{n:>3}%] {name}",flush=True),
        )
        report["status"]="completed"
        report["results"]=result
        report["model_file"]="observed-surfaces.glb"
        report["point_cloud_file"]="predicted-cloud.ply"
    except Exception as exc:
        report["status"]="failed"
        report["error"]=f"{type(exc).__name__}: {exc}"
        report["traceback_tail"]=traceback.format_exc()[-2000:]
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Evaluation:",args.out/"evaluation.json",flush=True)
    if report["status"]!="completed":
        print(report.get("error"),file=sys.stderr)
        raise SystemExit(1)
    print("Generated 3D preview:",args.out/"observed-surfaces.glb")
    print("Check visual fidelity before claiming reconstruction success.")
if __name__=="__main__":
    main()
