"""
inference/video.py
==================
Video metadata extraction and per-frame inference pipeline.
"""

import os
import tempfile
import time
from typing import Callable, Optional

import cv2
import numpy as np
import torch

from .constants import MODEL_TYPE_MAP, MODEL_COLORS_BGR, get_centermost_hot_heel_coords
from .helpers import extract_detection_confidence
from .models import cached_yolo, cached_depth_model, predict_depth


def get_video_metadata(video_bytes: bytes, ext: str = ".mp4") -> dict:
    """Return fps, duration (seconds), width, height, total_frames for a video."""
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    tmp.write(video_bytes)
    tmp.close()
    try:
        cap          = cv2.VideoCapture(tmp.name)
        fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    finally:
        os.unlink(tmp.name)
    duration = total_frames / fps if fps > 0 else 0.0
    return {"fps": fps, "duration": duration, "width": width, "height": height, "total_frames": total_frames}


def _process_frame_bgr(
    image_bgr: np.ndarray,
    yolo,
    model_assets: dict,
    depth_model_keys: list,
    device: torch.device,
    yolo_conf: float,
):
    """Run YOLO + depth on one BGR frame. Returns (result_dict, annotated_bgr)."""
    H, W = image_bgr.shape[:2]
    yolo_results = yolo(image_bgr, conf=yolo_conf, verbose=False, device=device)
    hot_heel_box = get_centermost_hot_heel_coords(yolo_results[0], W)
    det_conf     = extract_detection_confidence(yolo_results[0], hot_heel_box)

    no_det = {
        "detection_found":       False,
        "detection_confidence":  None,
        "depth_per_model":       {k: None for k in depth_model_keys},
    }
    if hot_heel_box is None:
        return no_det, image_bgr.copy()

    x1, y1, x2, y2 = [int(v) for v in hot_heel_box]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

    depth_per_model: dict = {}
    for key in depth_model_keys:
        m, input_size, _, _ = model_assets[key]
        depth_map = predict_depth(m, MODEL_TYPE_MAP[key], image_bgr, input_size, device)
        depth_per_model[key] = float(depth_map[cy, cx])

    annotated = image_bgr.copy()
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

    return {
        "detection_found":       True,
        "detection_confidence":  det_conf,
        "depth_per_model":       depth_per_model,
    }, annotated


def run_video_inference(
    video_bytes: bytes,
    depth_model_keys: list,
    device_str: str,
    confidence_threshold: int = 50,
    time_start: float = 0.0,
    time_end: Optional[float] = None,
    target_fps: Optional[float] = None,
    video_ext: str = ".mp4",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """
    Per-frame YOLO + depth inference on a video clip.

    Returns:
        per_frame_results       : list of {frame_time, frame_idx, detection_found,
                                           detection_confidence, depth_per_model}
        annotated_video_bytes   : bytes (MP4) or None
        encoders                : {model_key: encoder_name}
        device_used             : str
        inference_time_ms       : float
        native_fps              : float
        target_fps              : float
        total_frames_processed  : int
    """
    actual_dev = "cuda" if (device_str == "GPU" and torch.cuda.is_available()) else "cpu"
    device     = torch.device(actual_dev)
    yolo_conf  = max(0.01, min(0.99, confidence_threshold / 100.0))
    t0         = time.perf_counter()
    n_models   = max(len(depth_model_keys), 1)

    tmp_in = tempfile.NamedTemporaryFile(suffix=video_ext, delete=False)
    tmp_in.write(video_bytes)
    tmp_in.close()

    try:
        cap        = cv2.VideoCapture(tmp_in.name)
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_vid  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration   = total_vid / native_fps

        if time_end is None or time_end > duration:
            time_end = duration
        if target_fps is None or target_fps > native_fps:
            target_fps = native_fps

        step = 1.0 / max(target_fps, 0.001)
        frame_times: list[float] = []
        t = time_start
        while t < time_end:
            frame_times.append(t)
            t += step

        if progress_cb:
            progress_cb(0.02, "Loading models…")
        yolo = cached_yolo()

        model_assets: dict = {}
        for i, key in enumerate(depth_model_keys):
            if progress_cb:
                progress_cb(0.05 + (i / n_models) * 0.15, f"Loading {key}…")
            m, input_size, max_depth, enc_name = cached_depth_model(MODEL_TYPE_MAP[key], actual_dev)
            model_assets[key] = (m, input_size, max_depth, enc_name)

        encoders           = {k: v[3] for k, v in model_assets.items()}
        total_frames       = len(frame_times)
        per_frame_results: list[dict] = []
        annotated_frames:  list[np.ndarray] = []

        for fi, ft in enumerate(frame_times):
            if progress_cb and (fi % 5 == 0 or fi == total_frames - 1):
                progress_cb(
                    0.20 + (fi / max(total_frames, 1)) * 0.75,
                    f"Frame {fi + 1}/{total_frames} ({ft:.1f}s)…",
                )
            cap.set(cv2.CAP_PROP_POS_MSEC, ft * 1000)
            ret, frame_bgr = cap.read()
            if not ret:
                continue

            frame_result, annotated_bgr = _process_frame_bgr(
                frame_bgr, yolo, model_assets, depth_model_keys, device, yolo_conf
            )
            frame_result["frame_time"] = ft
            frame_result["frame_idx"]  = fi
            per_frame_results.append(frame_result)
            annotated_frames.append(annotated_bgr)

        cap.release()

        if progress_cb:
            progress_cb(0.96, "Encoding annotated video…")

        annotated_video_bytes = None
        if annotated_frames:
            tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            tmp_out.close()
            try:
                out_writer = None
                for fc_str in ("avc1", "mp4v"):
                    fc = cv2.VideoWriter_fourcc(*fc_str)
                    out_writer = cv2.VideoWriter(tmp_out.name, fc, float(target_fps), (width, height))
                    if out_writer.isOpened():
                        break
                    out_writer.release()
                    out_writer = None
                if out_writer is not None:
                    for frm in annotated_frames:
                        out_writer.write(frm)
                    out_writer.release()
                    with open(tmp_out.name, "rb") as f:
                        annotated_video_bytes = f.read()
            finally:
                os.unlink(tmp_out.name)

        if progress_cb:
            progress_cb(1.0, "Done!")

        return {
            "per_frame_results":      per_frame_results,
            "annotated_video_bytes":  annotated_video_bytes,
            "encoders":               encoders,
            "device_used":            actual_dev,
            "inference_time_ms":      round((time.perf_counter() - t0) * 1000, 1),
            "native_fps":             native_fps,
            "target_fps":             target_fps,
            "total_frames_processed": len(per_frame_results),
        }
    finally:
        os.unlink(tmp_in.name)
