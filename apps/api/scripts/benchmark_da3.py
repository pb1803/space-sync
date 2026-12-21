"""Benchmark official DA3 Small/Base on actual Space Sync photographs.

Runs locally; output numbers are measured, never guessed. First use downloads
weights. No model code/weights are stored in the GitHub repository.

Windows:
  python scripts/benchmark_da3.py --images uploads/<capture-uuid> --models small,base --counts 1,2,4,6 --out da3-benchmark
"""
from __future__ import annotations

import argparse
from pathlib import Path
import gc
import json
import time
import traceback

import numpy as np

IDS = {"small": "depth-anything/DA3-SMALL", "base": "depth-anything/DA3-BASE"}


def selected_images(path: Path) -> list[Path]:
    if not path.is_dir():
        raise ValueError(f"Image directory not found: {path}")
    allowed = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(
        p for p in path.iterdir() if p.is_file() and p.suffix.lower() in allowed
        and not p.stem.endswith("-preview")
        and not p.stem.startswith("original-")
    )
    if not files:
        raise ValueError("No input images found. Choose upload capture directory or photograph folder.")
    return files


def run_benchmark(
    image_paths: list[Path], models: list[str], counts: list[int],
    output_dir: Path, process_res: int = 392, export_glb: bool = False,
) -> list[dict]:
    import torch
    from depth_anything_3.api import DepthAnything3
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    for model_name in models:
        if model_name not in IDS:
            raise ValueError(f"Unknown model: {model_name}")
        model = None
        try:
            start = time.perf_counter()
            model = DepthAnything3.from_pretrained(IDS[model_name]).to(device=device).eval()
            load_seconds = round(time.perf_counter()-start, 2)
            for count in counts:
                n = min(count, len(image_paths))
                selected = [str(p) for p in image_paths[:n]]
                row = {
                    "model": model_name, "checkpoint": IDS[model_name], "device": device,
                    "input_count": n, "resolution": process_res,
                    "file_names": [p.name for p in image_paths[:n]],
                    "model_load_seconds": load_seconds,
                }
                try:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        prediction = model.inference(
                            image=selected, process_res=process_res,
                            export_dir=str(output_dir/f"{model_name}-{n}views") if export_glb else None,
                            export_format="glb" if export_glb else "mini_npz",
                            show_cameras=False,
                        )
                    if device == "cuda":
                        torch.cuda.synchronize()
                    depth = np.asarray(prediction.depth)
                    exts = getattr(prediction, "extrinsics", None)
                    conf = getattr(prediction, "conf", None)
                    if depth.ndim != 3 or depth.shape[0] != n or not np.isfinite(depth).all():
                        raise ValueError(f"Invalid depth shape/values: {depth.shape}")
                    pose_span=None
                    if exts is not None and np.asarray(exts).shape==(n,3,4):
                        matrices=np.asarray(exts,dtype=np.float64)
                        centers=-np.einsum("nij,ni->nj",matrices[:,:,:3].transpose(0,2,1),matrices[:,:,3])
                        if np.isfinite(centers).all():
                            pose_span=float(np.linalg.norm(np.ptp(centers,axis=0)))
                    row.update({
                        "pose_center_span_arbitrary_units":pose_span,
                        "status":"ok",
                        "inference_seconds":round(time.perf_counter()-t0,2),
                        "depth_shape":list(depth.shape),
                        "depth_range":[float(np.quantile(depth,.02)),float(np.quantile(depth,.98))],
                        "extrinsics_shape":list(np.asarray(exts).shape) if exts is not None else None,
                        "confidence_available":conf is not None,
                        "cuda_peak_allocated_mib":round(torch.cuda.max_memory_allocated()/1048576,1) if device=="cuda" else None,
                        "cuda_peak_reserved_mib":round(torch.cuda.max_memory_reserved()/1048576,1) if device=="cuda" else None,
                    })
                    # A real artifact for visual assessment; not an accuracy claim.
                    first=depth[0];lo,hi=np.quantile(first,[.02,.98])
                    colored=cv2.applyColorMap((255*np.clip((first-lo)/max(hi-lo,1e-5),0,1)).astype(np.uint8),cv2.COLORMAP_TURBO)
                    cv2.imwrite(str(output_dir/f"{model_name}-{n}views-depth.jpg"),colored)
                    del prediction,depth
                except Exception as exc:
                    row["status"]="failed"
                    row["error"]=f"{type(exc).__name__}: {str(exc)[:800]}"
                    row["traceback_tail"]=traceback.format_exc()[-1200:]
                results.append(row)
                (output_dir/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
                if device=="cuda":
                    torch.cuda.empty_cache()
        except Exception as exc:
            results.append({
                "model":model_name,"device":device,"status":"model_load_failed",
                "error":f"{type(exc).__name__}: {exc}",
                "traceback_tail":traceback.format_exc()[-1200:],
            })
            (output_dir/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        finally:
            del model
            gc.collect()
            if device=="cuda":
                torch.cuda.empty_cache()
    return results


def main():
    parser=argparse.ArgumentParser(description="Benchmark DA3 on actual room photos")
    parser.add_argument("--images",type=Path,required=True,help="Directory of photos or capture frames")
    parser.add_argument("--models",default="small",help="small,base or small,base")
    parser.add_argument("--counts",default="1,2,4,6",help="Comma-separated counts, no more than 8 on 6GB GPU")
    parser.add_argument("--resolution",type=int,default=392,choices=[280,336,392,448,504])
    parser.add_argument("--indices",default="",help="Optional zero-based photo indices, e.g. 0,4,5,7 for one connected viewpoint group")
    parser.add_argument("--export-glb",action="store_true",help="Also export official DA3 point-cloud GLBs for model comparison")
    parser.add_argument("--out",type=Path,default=Path("da3-benchmark"))
    args=parser.parse_args()
    models=[x.strip().lower() for x in args.models.split(",")]
    counts=sorted({int(x) for x in args.counts.split(",")})
    if not counts or min(counts)<1 or max(counts)>8:
        parser.error("Counts must be between 1 and 8; start with 1,2,4 on 6GB GPUs.")
    photos=selected_images(args.images)
    if args.indices:
        try:
            indices=[int(x.strip()) for x in args.indices.split(",")]
        except ValueError:
            parser.error("--indices must contain comma-separated integers")
        if len(set(indices))!=len(indices) or any(i<0 or i>=len(photos) for i in indices):
            parser.error("--indices contains a repeated or out-of-range frame")
        photos=[photos[i] for i in indices]
    results=run_benchmark(photos,models,counts,args.out,args.resolution,args.export_glb)
    print("Saved",args.out/"results.json")
    for row in results:
        print(row.get("model"),row.get("input_count"),row["status"],
              row.get("inference_seconds"),"seconds; peak MiB",
              row.get("cuda_peak_reserved_mib"),row.get("error",""))


if __name__=="__main__":
    main()
