"""
inference/models.py
===================
YOLO and depth model loading, Streamlit caching, and depth prediction.
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F

from .constants import (
    _MODELS_DIR,
    YOLO_WEIGHTS,
    DEPTH_CHECKPOINTS,
    MODEL_TYPE_MAP,
    REPO_MAP,
    image_to_tensor,
)


# ── Internal helpers ──────────────────────────────────────────────────────────
def _patch_beit_drop_path():
    try:
        from timm.models.beit import Block as BeitBlock
        if not hasattr(BeitBlock, "drop_path"):
            BeitBlock.drop_path = property(lambda self: self.drop_path1)
    except Exception:
        pass


def _load_finetuned(checkpoint_path: str, model_type: str, device: torch.device):
    ckpt         = torch.load(checkpoint_path, map_location=device)
    encoder_name = ckpt.get("encoder", "vitl" if model_type != "zoe" else "ZoeD_N")
    input_size   = ckpt.get("input_size", 518)
    max_depth    = ckpt.get("max_depth", 10.0)

    if model_type == "da2":
        from transformers import AutoModelForDepthEstimation
        model = AutoModelForDepthEstimation.from_pretrained(REPO_MAP[encoder_name])
        model.load_state_dict(ckpt["model_state_dict"], strict=False)

    elif model_type == "da3":
        da3_root = _MODELS_DIR / "Depth-Anything-3"
        if not da3_root.exists():
            da3_root = _MODELS_DIR / "Depth-Anything-3-main"
        src = str(da3_root / "src")
        if src not in sys.path:
            sys.path.append(src)
        from depth_anything_3.api import DepthAnything3
        _v3_map = {"vits": "da3-small", "vitb": "da3-base", "vitl": "da3-large"}
        model = DepthAnything3(model_name=_v3_map.get(encoder_name, encoder_name))
        model.load_state_dict(ckpt["model_state_dict"], strict=False)

    elif model_type == "zoe":
        _patch_beit_drop_path()
        _orig_lsd = torch.nn.Module.load_state_dict

        def _lenient(self, state_dict, strict=True, assign=False):
            clean = {k: v for k, v in state_dict.items()
                     if "relative_position_index" not in k}
            return _orig_lsd(self, clean, strict=False, assign=assign)

        torch.nn.Module.load_state_dict = _lenient
        try:
            model = torch.hub.load(
                "isl-org/ZoeDepth", encoder_name, pretrained=False, trust_repo=True
            )
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        finally:
            torch.nn.Module.load_state_dict = _orig_lsd
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device).eval()
    return model, input_size, max_depth, encoder_name


# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def cached_yolo():
    from ultralytics import YOLO
    return YOLO(str(YOLO_WEIGHTS))


@st.cache_resource(show_spinner=False)
def cached_depth_model(model_type: str, device_str: str):
    """Cache key = (model_type, device_str). Returns (model, input_size, max_depth, encoder_name)."""
    device = torch.device(device_str)
    return _load_finetuned(str(DEPTH_CHECKPOINTS[model_type]), model_type, device)


# ── Depth prediction ──────────────────────────────────────────────────────────
@torch.no_grad()
def predict_depth(
    model, model_type: str, image_bgr: np.ndarray,
    input_size: int, device: torch.device
) -> np.ndarray:
    H_orig, W_orig = image_bgr.shape[:2]
    img_t = image_to_tensor(image_bgr, input_size).to(device)

    if model_type == "da2":
        outputs    = model(pixel_values=img_t)
        pred_depth = outputs.predicted_depth.unsqueeze(1)
    elif model_type == "da3":
        outputs    = model.model(x=img_t.unsqueeze(1))
        pred_depth = outputs["depth"]
        if pred_depth.dim() == 3:
            pred_depth = pred_depth.unsqueeze(1)
    elif model_type == "zoe":
        outputs    = model(img_t)
        pred_depth = outputs["metric_depth"] if isinstance(outputs, dict) else outputs

    pred_depth = F.interpolate(
        pred_depth, size=(H_orig, W_orig), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy()

    return pred_depth


# ── Public utility ────────────────────────────────────────────────────────────
def cuda_available() -> bool:
    return torch.cuda.is_available()
