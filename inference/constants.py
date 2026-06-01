"""
inference/constants.py
======================
Shared paths, colour maps, model-key mappings, and depth-util imports.
All other inference modules import from here so sys.path is set once.
"""

import sys
from pathlib import Path

_ROOT       = Path(__file__).parent.parent
_MODELS_DIR = _ROOT / "models"

if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from training_depth.helpers.depth_utils import (  # noqa: E402 (path set above)
    REPO_MAP,
    get_centermost_hot_heel_coords,
    image_to_tensor,
)

# ── Weight / checkpoint paths ─────────────────────────────────────────────────
YOLO_WEIGHTS = (
    _MODELS_DIR
    / "hotheel_yolo26_run_100epochs-2026"
    / "hotheel_yolo26_run_100epochs"
    / "weights"
    / "best.pt"
)

DEPTH_CHECKPOINTS = {
    "da2": _MODELS_DIR / "training_depth" / "checkpoints_nordost"     / "best.pt",
    "da3": _MODELS_DIR / "training_depth" / "checkpoints_v3_nordost"  / "best.pt",
    "zoe": _MODELS_DIR / "training_depth" / "checkpoints_zoe_nordost" / "best.pt",
}

# ── Model-key mappings ────────────────────────────────────────────────────────
MODEL_TYPE_MAP = {"DA2": "da2", "DA3": "da3", "ZOE": "zoe"}

# BGR label colours per depth model (used for OpenCV annotations)
MODEL_COLORS_BGR = {
    "DA2": (0, 255, 255),    # cyan
    "DA3": (80, 180, 255),   # sky-blue
    "ZOE": (0, 220, 100),    # green
}
