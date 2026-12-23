"""Analyze *observed* DA3 benchmark JSON without inventing GPU results.

Reads one or more outputs from apps/api/scripts/benchmark_da3.py.
Optional --reference-colmap provides independently observed SfM metrics.
Unmeasured entries are explicitly reported as unavailable.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics


def summarize(rows: list[dict]) -> list[dict]:
    successful = defaultdict(list)
    failures = defaultdict(list)
    for row in rows:
        key = (row.get("model", "unknown"), row.get("input_count"), row.get("resolution"))
        if row.get("status") == "ok":
            successful[key].append(row)
        else:
            failures[key].append(str(row.get("error", row.get("status", "failed"))))
    output = []
    for key in sorted(set(successful)|set(failures), key=lambda x:(str(x[0]),int(x[1] or 0),int(x[2] or 0))):
        tests = successful[key]
        times = [float(r["inference_seconds"]) for r in tests
                 if isinstance(r.get("inference_seconds"),(int,float))
                 and math.isfinite(r["inference_seconds"])]
        mem = [float(r["cuda_peak_reserved_mib"]) for r in tests
               if isinstance(r.get("cuda_peak_reserved_mib"),(int,float))
               and math.isfinite(r["cuda_peak_reserved_mib"])]
        output.append({
            "model":key[0], "views":key[1], "resolution":key[2],
            "successes":len(tests), "failures":len(failures[key]),
            "median_inference_seconds":round(statistics.median(times),3) if times else None,
            "min_inference_seconds":min(times) if times else None,
            "max_inference_seconds":max(times) if times else None,
            "median_peak_cuda_reserved_mib":round(statistics.median(mem),1) if mem else None,
            "observed_devices":sorted(set(str(r.get("device","unknown")) for r in tests)),
            "errors":failures[key],
        })
    return output


def markdown(summary: list[dict]) -> str:
    header=("| Model | Views | Res | Runs OK/failed | Median inference (s) | "
            "Median peak CUDA reserved (MiB) |")
    lines=[header,"|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        latency=r["median_inference_seconds"]
        memory=r["median_peak_cuda_reserved_mib"]
        lines.append("| "+ " | ".join([
            str(r["model"]),str(r["views"]),str(r["resolution"]),
            f'{r["successes"]}/{r["failures"]}',
            f'{latency:.3f}' if latency is not None else "not measured",
            f'{memory:.1f}' if memory is not None else "not measured",
        ])+" |")
    if not summary:
        lines.append("| No benchmark outputs supplied | — | — | 0/0 | not measured | not measured |")
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("files",type=Path,nargs="+",help="Actual DA3 results.json files")
    parser.add_argument("--out",type=Path,default=Path("evals/results/da3-summary.md"))
    args=parser.parse_args()
    combined=[]
    for path in args.files:
        data=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data,list):parser.error(f"{path} is not a benchmark result list")
        combined.extend(data)
    report=(
        "# DA3 Small/Base — observed benchmark summary\n\n"
        "Source files: "+", ".join(f"`{p}`" for p in args.files)+"\n\n"
        "These numbers measure inference wall time and peak PyTorch CUDA reserved "
        "memory. They are **not** scene-reconstruction accuracy or a direct "
        "comparison with COLMAP's sparse point counts.\n\n"
        +markdown(summarize(combined))+"\n\n"
        "For reliable performance comparisons, rerun each condition multiple "
        "times at the same resolution, view sequence, CUDA environment and "
        "cache/warm-up policy. Record output quality separately.\n"
    )
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(report,encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
