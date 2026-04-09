"""
inference_runner.py
===================
Streamlit-compatible inference wrapper.
Loads YOLO + depth models once (cached) and runs the full pipeline
on raw image bytes supplied by the Streamlit app.
"""

import io
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
_ROOT       = Path(__file__).parent
_MODELS_DIR = _ROOT / "models"

if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from training_depth.helpers.depth_utils import (
    REPO_MAP,
    get_centermost_hot_heel_coords,
    image_to_tensor,
)

# ── Asset paths ───────────────────────────────────────────────────────────────
_YOLO_WEIGHTS = (
    _MODELS_DIR
    / "hotheel_yolo26_run_100epochs-2026"
    / "hotheel_yolo26_run_100epochs"
    / "weights"
    / "best.pt"
)

_DEPTH_CHECKPOINTS = {
    "da2": _MODELS_DIR / "training_depth" / "checkpoints_nordost"     / "best.pt",
    "da3": _MODELS_DIR / "training_depth" / "checkpoints_v3_nordost"  / "best.pt",
    "zoe": _MODELS_DIR / "training_depth" / "checkpoints_zoe_nordost" / "best.pt",
}

_MODEL_TYPE_MAP = {"DA2": "da2", "DA3": "da3", "ZOE": "zoe"}


# ── Internal helpers ──────────────────────────────────────────────────────────
def _patch_beit_drop_path():
    try:
        from timm.models.beit import Block as BeitBlock
        if not hasattr(BeitBlock, "drop_path"):
            BeitBlock.drop_path = property(lambda self: self.drop_path1)
    except Exception:
        pass


def _load_finetuned(checkpoint_path: str, model_type: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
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


# ── Cached model loaders ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _cached_yolo():
    from ultralytics import YOLO
    return YOLO(str(_YOLO_WEIGHTS))


@st.cache_resource(show_spinner=False)
def _cached_depth_model(model_type: str, device_str: str):
    """
    Cache key = (model_type, device_str).
    Returns (model, input_size, max_depth, encoder_name).
    """
    device = torch.device(device_str)
    return _load_finetuned(str(_DEPTH_CHECKPOINTS[model_type]), model_type, device)


# ── Depth prediction ──────────────────────────────────────────────────────────
@torch.no_grad()
def _predict_depth(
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


# ── Public API ────────────────────────────────────────────────────────────────
def cuda_available() -> bool:
    """Return True if a CUDA-capable GPU is visible to PyTorch."""
    return torch.cuda.is_available()


def _extract_detection_confidence(yolo_result, hot_heel_box) -> Optional[float]:
    """Match *hot_heel_box* coords back to a YOLO box and return its confidence."""
    if hot_heel_box is None:
        return None
    x1r, y1r, x2r, y2r = hot_heel_box
    for box in yolo_result.boxes:
        cls_id   = int(box.cls[0].cpu().item())
        cls_name = yolo_result.names[cls_id].lower()
        if "hot" in cls_name and "heel" in cls_name:
            bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
            if abs(bx1 - x1r) < 1.0 and abs(by1 - y1r) < 1.0:
                return float(box.conf[0].cpu().item())
    return None


def _depth_consistency(depth: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[float]:
    """
    Spatial consistency score (0–1) for depth values inside the bounding box.
    Score = 1 − min(CV, 1) where CV = std / mean.
    Higher = more spatially uniform depth → higher estimation confidence.
    """
    roi = depth[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    mean_d = float(roi.mean())
    std_d  = float(roi.std())
    if mean_d < 1e-6:
        return None
    cv = std_d / mean_d
    return float(max(0.0, 1.0 - min(cv, 1.0)))


def run_inference(
    image_bytes: bytes,
    depth_model_key: str,
    device_str: str,
    confidence_threshold: int = 50,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """
    Run YOLO hot-heel detection + depth estimation on raw image bytes.

    Args:
        confidence_threshold : YOLO detection confidence threshold (0–100 int)

    Returns a dict with:
        detection_found      : bool
        detection_confidence : float | None   (YOLO score, 0–1)
        depth_value          : float | None   (metres at hot-heel centre)
        depth_min            : float | None
        depth_max            : float | None
        depth_consistency    : float | None   (spatial consistency 0–1)
        annotated_image_bytes: bytes | None   (PNG)
        inference_time_ms    : float
        device_used          : str            ('cuda' | 'cpu')
        encoder              : str
    """
    model_type = _MODEL_TYPE_MAP[depth_model_key]
    actual_dev = "cuda" if (device_str == "GPU" and torch.cuda.is_available()) else "cpu"
    device     = torch.device(actual_dev)
    yolo_conf  = max(0.01, min(0.99, confidence_threshold / 100.0))
    t0         = time.perf_counter()

    if progress_cb:
        progress_cb(0.05, "Loading YOLO detection model…")
    yolo = _cached_yolo()

    if progress_cb:
        progress_cb(0.20, f"Loading {depth_model_key} depth model…")
    model, input_size, _max_depth, encoder = _cached_depth_model(model_type, actual_dev)

    if progress_cb:
        progress_cb(0.40, f"Running hot-heel detection (conf ≥ {confidence_threshold}%)…")
    nparr     = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Could not decode image — unsupported format or corrupted file.")
    H, W = image_bgr.shape[:2]

    yolo_results = yolo(image_bgr, conf=yolo_conf, verbose=False)
    hot_heel_box = get_centermost_hot_heel_coords(yolo_results[0], W)
    det_conf     = _extract_detection_confidence(yolo_results[0], hot_heel_box)

    if hot_heel_box is None:
        return {
            "detection_found":       False,
            "detection_confidence":  None,
            "depth_value":           None,
            "depth_min":             None,
            "depth_max":             None,
            "depth_consistency":     None,
            "annotated_image_bytes": None,
            "inference_time_ms":     round((time.perf_counter() - t0) * 1000, 1),
            "device_used":           actual_dev,
            "encoder":               encoder,
        }

    if progress_cb:
        progress_cb(0.60, f"Running {depth_model_key} depth inference…")
    depth = _predict_depth(model, model_type, image_bgr, input_size, device)

    if progress_cb:
        progress_cb(0.85, "Annotating output image…")

    x1, y1, x2, y2 = [int(v) for v in hot_heel_box]
    cx, cy          = (x1 + x2) // 2, (y1 + y2) // 2
    center_depth    = float(depth[cy, cx])
    consistency     = _depth_consistency(depth, x1, y1, x2, y2)

    # Draw annotation (mirrors batch_inference_trained_depth.py)
    annotated = image_bgr.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(annotated, (cx, cy), 5, (0, 0, 255), -1)
    label = f"Depth: {center_depth:.2f}m"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(
        annotated,
        (x1, max(y1 - th - 10, 0)),
        (x1 + tw + 10, max(y1, th + 10)),
        (0, 0, 0), -1,
    )
    cv2.putText(
        annotated, label,
        (x1 + 5, max(y1 - 5, th + 5)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
    )

    # BGR → RGB → PNG bytes
    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")

    inference_time_ms = round((time.perf_counter() - t0) * 1000, 1)
    if progress_cb:
        progress_cb(1.0, "Done!")

    return {
        "detection_found":       True,
        "detection_confidence":  det_conf,
        "depth_value":           center_depth,
        "depth_min":             float(depth.min()),
        "depth_max":             float(depth.max()),
        "depth_consistency":     consistency,
        "annotated_image_bytes": buf.getvalue(),
        "inference_time_ms":     inference_time_ms,
        "device_used":           actual_dev,
        "encoder":               encoder,
    }
