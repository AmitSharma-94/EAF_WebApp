"""
inference/helpers.py
====================
Small utility functions shared by image and video inference.
"""

from typing import Optional

import numpy as np


def extract_detection_confidence(yolo_result, hot_heel_box) -> Optional[float]:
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


def depth_consistency(
    depth: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> Optional[float]:
    """
    Spatial consistency score (0–1) for depth values inside the bounding box.
    Score = 1 − min(CV, 1)  where CV = std / mean.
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
