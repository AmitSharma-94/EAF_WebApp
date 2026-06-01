"""
ui/state.py
===========
Session-state defaults and shared navigation helpers.
"""

import streamlit as st

SCREENS = ["upload_screen", "config_screen", "results_screen"]

DEFAULTS = {
    "current_screen":        "upload_screen",
    "uploaded_files":        [],
    "uploaded_file":         None,
    "source_type":           None,       # "image_file" | "video_file" | "camera"
    "detection_model":       "Yolo",
    "depth_model":           "DA3",
    "depth_models":          ["DA3"],
    "device":                "GPU",
    "confidence":            25,
    "video_range":           (0, 60),
    "video_metadata":        None,       # dict from get_video_metadata
    "video_target_fps":      None,       # user-selected fps
    "video_inference_result": None,      # full result dict from run_video_inference
    "inference_time":        None,
    "inference_results":     None,
    "inference_results_list": [],
    "current_result_idx":    0,
}


def init_state():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def is_video() -> bool:
    return st.session_state.source_type == "video_file"


def nav_to(screen: str):
    st.session_state.current_screen = screen


def start_over():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
