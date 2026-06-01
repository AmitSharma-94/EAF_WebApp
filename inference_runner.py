"""
inference_runner.py — compatibility shim
========================================
Re-exports the public inference API from the inference/ package.
Kept so any external scripts that import from inference_runner still work.
"""

from inference import (
    run_inference,
    run_multi_model_inference,
    get_video_metadata,
    run_video_inference,
    cuda_available,
)

__all__ = [
    "run_inference",
    "run_multi_model_inference",
    "get_video_metadata",
    "run_video_inference",
    "cuda_available",
]
