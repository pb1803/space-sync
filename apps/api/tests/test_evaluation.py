"""Evaluation reports must reflect observed values, not fabricated rows."""
from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE=Path(__file__).resolve().parents[3]/"evals"/"summarize_da3.py"
spec=importlib.util.spec_from_file_location("space_sync_summarize_da3",MODULE)
assert spec and spec.loader
evals=importlib.util.module_from_spec(spec)
spec.loader.exec_module(evals)


def test_actual_result_median_keeps_missing_memory_unmeasured():
    rows=[
        {"model":"small","input_count":4,"resolution":392,"status":"ok",
         "inference_seconds":6.2,"cuda_peak_reserved_mib":2800.0,"device":"cuda"},
        {"model":"small","input_count":4,"resolution":392,"status":"failed",
         "error":"out of memory"},
        {"model":"small","input_count":4,"resolution":392,"status":"ok",
         "inference_seconds":8.4,"cuda_peak_reserved_mib":3600.0,"device":"cuda"},
        {"model":"base","input_count":4,"resolution":392,"status":"model_load_failed",
         "error":"not installed"},
    ]
    report=evals.summarize(rows)
    assert len(report)==2
    small=next(r for r in report if r["model"]=="small")
    assert small["successes"]==2
    assert small["failures"]==1
    assert small["median_inference_seconds"]==7.3
    assert small["median_peak_cuda_reserved_mib"]==3200.0
    base=next(r for r in report if r["model"]=="base")
    assert base["successes"]==0
    assert base["median_inference_seconds"] is None
    assert "not measured" in evals.markdown(report)


def test_empty_benchmark_never_fabricates_numbers():
    assert evals.summarize([])==[]
    assert "No benchmark outputs supplied" in evals.markdown([])
