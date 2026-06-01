"""
inference/image.py
==================
Single-image and multi-model image inference pipelines.
"""

import io
import time
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from .constants import MODEL_TYPE_MAP, MODEL_COLORS_BGR, get_centermost_hot_heel_coords
from .helpers import extract_detection_confidence, depth_consistency
from .models import cached_yolo, cached_depth_model, predict_depth


def run_inference(
    image_bytes: bytes,
    depth_model_key: str,
    device_str: str,
    confidence_threshold: int = 50,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """
    Run YOLO hot-heel detection + single depth model on raw image bytes.

    Returns a dict with:
        detection_found, detection_confidence, depth_value, depth_min, depth_max,
        depth_consistency, annotated_image_bytes, inference_time_ms, device_used, encoder
    """
    model_type = MODEL_TYPE_MAP[depth_model_key]
    actual_dev = "cuda" if (device_str == "GPU" and torch.cuda.is_available()) else "cpu"
    device     = torch.device(actual_dev)
    yolo_conf  = max(0.01, min(0.99, confidence_threshold / 100.0))
    t0         = time.perf_counter()

    if progress_cb:
        progress_cb(0.05, "Loading YOLO detection model…")
    yolo = cached_yolo()

    if progress_cb:
        progress_cb(0.20, f"Loading {depth_model_key} depth model…")
    model, input_size, _max_depth, encoder = cached_depth_model(model_type, actual_dev)

    if progress_cb:
        progress_cb(0.40, f"Running hot-heel detection (conf ≥ {confidence_threshold}%)…")
    nparr     = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Could not decode image — unsupported format or corrupted file.")
    H, W = image_bgr.shape[:2]

    yolo_results = yolo(image_bgr, conf=yolo_conf, verbose=False, device=device)
    hot_heel_box = get_centermost_hot_heel_coords(yolo_results[0], W)
    det_conf     = extract_detection_confidence(yolo_results[0], hot_heel_box)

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
    depth = predict_depth(model, model_type, image_bgr, input_size, device)

    if progress_cb:
        progress_cb(0.85, "Annotating output image…")

    x1, y1, x2, y2 = [int(v) for v in hot_heel_box]
    cx, cy          = (x1 + x2) // 2, (y1 + y2) // 2
    center_depth    = float(depth[cy, cx])
    consistency     = depth_consistency(depth, x1, y1, x2, y2)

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

    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")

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
        "inference_time_ms":     round((time.perf_counter() - t0) * 1000, 1),
        "device_used":           actual_dev,
        "encoder":               encoder,
    }


def run_multi_model_inference(
    image_bytes: bytes,
    depth_model_keys: list,
    device_str: str,
    confidence_threshold: int = 50,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """
    Run YOLO once, then run each depth model in *depth_model_keys*.

    Progress bands
    ──────────────
    0.00–0.05  load YOLO
    0.05–0.30  load depth models  (0.25 / n  each)
    0.30–0.50  YOLO inference
    0.50–0.85  depth inference    (0.35 / n  each)
    0.85–1.00  annotation + encode

    Returns a dict with:
        detection_found, detection_confidence, depth_per_model, depth_value,
        depth_min, depth_max, depth_consistency, annotated_image_bytes,
        inference_time_ms, device_used, encoder, encoders
    """
    actual_dev = "cuda" if (device_str == "GPU" and torch.cuda.is_available()) else "cpu"
    device     = torch.device(actual_dev)
    yolo_conf  = max(0.01, min(0.99, confidence_threshold / 100.0))
    t0         = time.perf_counter()
    n_models   = max(len(depth_model_keys), 1)

    if progress_cb:
        progress_cb(0.02, "Loading YOLO detection model…")
    yolo = cached_yolo()

    model_assets: dict = {}
    for i, key in enumerate(depth_model_keys):
        model_type = MODEL_TYPE_MAP[key]
        if progress_cb:
            progress_cb(0.05 + (i / n_models) * 0.25, f"Loading {key} depth model…")
        m, input_size, max_depth, enc_name = cached_depth_model(model_type, actual_dev)
        model_assets[key] = (m, input_size, max_depth, enc_name)

    if progress_cb:
        progress_cb(0.32, f"Running hot-heel detection (conf ≥ {confidence_threshold}%)…")
    nparr     = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Could not decode image — unsupported format or corrupted file.")
    H, W = image_bgr.shape[:2]

    yolo_results = yolo(image_bgr, conf=yolo_conf, verbose=False, device=device)
    hot_heel_box = get_centermost_hot_heel_coords(yolo_results[0], W)
    det_conf     = extract_detection_confidence(yolo_results[0], hot_heel_box)

    first_key     = depth_model_keys[0] if depth_model_keys else None
    first_encoder = model_assets[first_key][3] if first_key else "—"
    encoders      = {k: v[3] for k, v in model_assets.items()}

    if hot_heel_box is None:
        return {
            "detection_found":       False,
            "detection_confidence":  None,
            "depth_per_model":       {k: None for k in depth_model_keys},
            "depth_value":           None,
            "depth_min":             None,
            "depth_max":             None,
            "depth_consistency":     None,
            "annotated_image_bytes": None,
            "inference_time_ms":     round((time.perf_counter() - t0) * 1000, 1),
            "device_used":           actual_dev,
            "encoder":               first_encoder,
            "encoders":              encoders,
        }

    x1, y1, x2, y2 = [int(v) for v in hot_heel_box]
    cx, cy          = (x1 + x2) // 2, (y1 + y2) // 2

    depth_per_model: dict = {}
    consistency           = None
    depth_min             = None
    depth_max             = None

    for i, key in enumerate(depth_model_keys):
        m, input_size, _, _ = model_assets[key]
        model_type           = MODEL_TYPE_MAP[key]
        if progress_cb:
            progress_cb(0.50 + (i / n_models) * 0.35, f"Running {key} depth inference…")
        depth_map = predict_depth(m, model_type, image_bgr, input_size, device)
        depth_per_model[key] = float(depth_map[cy, cx])
        if i == 0:
            consistency = depth_consistency(depth_map, x1, y1, x2, y2)
            depth_min   = float(depth_map.min())
            depth_max   = float(depth_map.max())

    valid_depths = [v for v in depth_per_model.values() if v is not None]
    depth_value  = float(np.mean(valid_depths)) if valid_depths else None

    if progress_cb:
        progress_cb(0.88, "Annotating output image…")

    annotated  = image_bgr.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(annotated, (cx, cy), 5, (0, 0, 255), -1)

    font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
    label_specs = []
    for key, dv in depth_per_model.items():
        txt = f"Depth ({key}): {dv:.2f}m" if dv is not None else f"Depth ({key}): N/A"
        (tw, th), _ = cv2.getTextSize(txt, font, font_scale, thickness)
        label_specs.append((txt, tw, th, MODEL_COLORS_BGR.get(key, (0, 255, 255))))

    if label_specs:
        row_h = max(th for _, _, th, _ in label_specs) + 8
        for row_idx, (txt, tw, th, color) in enumerate(label_specs):
            y_text = max(y1 - 6 - row_idx * row_h, th + 6)
            cv2.rectangle(annotated, (x1, y_text - th - 4), (x1 + tw + 10, y_text + 4), (15, 15, 15), cv2.FILLED)
            cv2.rectangle(annotated, (x1, y_text - th - 4), (x1 + tw + 10, y_text + 4), color, 1)
            cv2.putText(annotated, txt, (x1 + 5, y_text), font, font_scale, color, thickness, cv2.LINE_AA)

    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")

    if progress_cb:
        progress_cb(1.0, "Done!")

    return {
        "detection_found":       True,
        "detection_confidence":  det_conf,
        "depth_per_model":       depth_per_model,
        "depth_value":           depth_value,
        "depth_min":             depth_min,
        "depth_max":             depth_max,
        "depth_consistency":     consistency,
        "annotated_image_bytes": buf.getvalue(),
        "inference_time_ms":     round((time.perf_counter() - t0) * 1000, 1),
        "device_used":           actual_dev,
        "encoder":               first_encoder,
        "encoders":              encoders,
    }
