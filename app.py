"""
Hot Heel Detection Streamlit App
Author: AI IDE
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from inference_runner import run_multi_model_inference, cuda_available

# ────────────────────────────────────────────────────────────────────────────
# Page config
# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hot Heel Detector",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* ── suppress default Streamlit chrome ── */
    #MainMenu, header[data-testid="stHeader"], footer { display: none !important; }
    .stDeployButton { display: none !important; }
    [data-testid="stToolbar"] { display: none !important; }

    /* ── global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .block-container { padding-top: 1.5rem !important; }

    /* ── app background ── */
    .stApp {
        background: linear-gradient(135deg, #0a0f1e 0%, #0f172a 60%, #1a0a2e 100%);
        color: #e2e8f0;
    }

    /* ── branded header ── */
    .brand-header {
        text-align: center;
        padding: 1.2rem 0 0.8rem 0;
    }
    .brand-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin: 0;
        background: linear-gradient(90deg, #fb923c, #ef4444, #f97316);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .brand-header p {
        color: #64748b;
        font-size: 0.88rem;
        margin: 0.3rem 0 0 0;
        letter-spacing: 0.3px;
    }

    /* ── step navigation bar ── */
    .step-nav {
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 1rem 0 0.5rem 0;
        gap: 0;
    }
    .step-btn {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(30,41,59,0.6);
        border: 1px solid rgba(100,116,139,0.2);
        border-radius: 0;
        padding: 0.55rem 1.4rem;
        cursor: pointer;
        transition: all 0.2s ease;
        color: #64748b;
        font-size: 0.82rem;
        font-weight: 500;
        text-decoration: none;
    }
    .step-btn:first-child { border-radius: 10px 0 0 10px; }
    .step-btn:last-child  { border-radius: 0 10px 10px 0; }
    .step-btn.active {
        background: rgba(249,115,22,0.18);
        border-color: rgba(249,115,22,0.5);
        color: #fb923c;
        font-weight: 600;
    }
    .step-btn.done {
        background: rgba(34,197,94,0.10);
        border-color: rgba(34,197,94,0.3);
        color: #4ade80;
    }
    .step-btn.locked {
        cursor: not-allowed;
        opacity: 0.45;
    }
    .step-connector {
        width: 1px;
        height: 38px;
        background: rgba(100,116,139,0.2);
    }
    .step-dot {
        width: 8px; height: 8px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }

    /* ── step pill badge ── */
    .step-pill {
        display: inline-block;
        background: rgba(249,115,22,0.15);
        color: #fb923c;
        border: 1px solid rgba(249,115,22,0.4);
        border-radius: 999px;
        padding: 0.22rem 0.85rem;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.6px;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
    }

    /* ── card ── */
    .card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(100, 116, 139, 0.2);
        border-radius: 14px;
        padding: 1.4rem;
        backdrop-filter: blur(8px);
    }
    .card h3 {
        margin-top: 0;
        color: #f1f5f9;
        font-size: 1rem;
        font-weight: 600;
        border-bottom: 1px solid rgba(100,116,139,0.18);
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }

    /* ── control label ── */
    .ctrl-label {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        color: #94a3b8;
        margin: 0.9rem 0 0.3rem 0;
    }

    /* ── toggle chip group (hardware) ── */
    .chip-group { display: flex; gap: 0.5rem; margin-bottom: 0.3rem; }
    .chip {
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid rgba(100,116,139,0.3);
        background: rgba(30,41,59,0.8);
        color: #94a3b8;
        cursor: pointer;
        transition: all 0.15s;
    }
    .chip.active-gpu {
        background: rgba(139,92,246,0.2);
        border-color: rgba(139,92,246,0.6);
        color: #a78bfa;
    }
    .chip.active-cpu {
        background: rgba(56,189,248,0.15);
        border-color: rgba(56,189,248,0.5);
        color: #38bdf8;
    }

    /* ── media placeholder ── */
    .media-placeholder {
        background: rgba(10, 15, 30, 0.5);
        border: 2px dashed rgba(100,116,139,0.3);
        border-radius: 10px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 200px;
        color: #475569;
        font-size: 0.88rem;
        text-align: center;
        padding: 2rem;
        gap: 0.5rem;
    }

    /* ── metric row ── */
    .metric-row {
        background: rgba(10,15,30,0.5);
        border-left: 3px solid #f97316;
        border-radius: 0 8px 8px 0;
        padding: 0.55rem 1rem;
        margin-bottom: 0.65rem;
        transition: border-color 0.2s;
    }
    .metric-row:hover { border-left-color: #fb923c; }
    .metric-row.accent-blue  { border-left-color: #38bdf8; }
    .metric-row.accent-green { border-left-color: #4ade80; }
    .metric-row.accent-purple{ border-left-color: #a78bfa; }
    .metric-label {
        font-size: 0.68rem;
        color: #64748b;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        margin: 0;
    }
    .metric-value {
        font-size: 1.1rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.08rem 0 0 0;
    }

    /* ── annotated label ── */
    .annotated-label {
        color: #64748b;
        font-size: 0.8rem;
        margin-top: 0.5rem;
        text-align: center;
    }

    /* ── divider ── */
    .div-line {
        border: none;
        border-top: 1px solid rgba(100,116,139,0.15);
        margin: 0.8rem 0 1rem 0;
    }

    /* ── Streamlit element overrides ── */
    .stButton > button {
        background: linear-gradient(90deg, #f97316, #ef4444);
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        letter-spacing: 0.2px;
        transition: opacity 0.2s, transform 0.1s;
    }
    .stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }
    .stButton > button:active { transform: translateY(0); }

    /* secondary button style for nav */
    .btn-secondary > button {
        background: rgba(30,41,59,0.8) !important;
        border: 1px solid rgba(100,116,139,0.3) !important;
        color: #94a3b8 !important;
    }
    .btn-secondary > button:hover { border-color: #f97316 !important; color: #fb923c !important; }

    div[data-testid="stRadio"] > label { color: #94a3b8; font-size: 0.8rem; }
    div[data-testid="stRadio"] div[role="radio"] { border-color: rgba(100,116,139,0.4); }

    div[data-testid="stFileUploader"] { background: rgba(10,15,30,0.4); border-radius: 10px; }
    div[data-testid="stCameraInput"] { border-radius: 10px; overflow: hidden; }

    .stAlert { border-radius: 8px; }

    /* hide "Press Enter to apply" on sliders */
    small { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "current_screen": "upload_screen",
    "uploaded_files": [],       # list of UploadedFile objects
    "uploaded_file": None,      # kept for camera compatibility
    "source_type": None,        # "image_file" | "video_file" | "camera"
    "detection_model": "Yolo",
    "depth_model": "DA3",
    "depth_models": ["DA3"],
    "device": "GPU",
    "confidence": 25,
    "video_range": (10, 25),
    "inference_time": None,
    "inference_results": None,
    "inference_results_list": [],
    "current_result_idx": 0,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────
SCREENS = ["upload_screen", "config_screen", "results_screen"]

def is_video():
    return st.session_state.source_type == "video_file"

def nav_to(screen):
    st.session_state.current_screen = screen

def start_over():
    for key in list(st.session_state.keys()):
        del st.session_state[key]


# ────────────────────────────────────────────────────────────────────────────
# Branded header
# ────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="brand-header">
        <h1>🔥 Hot Heel Detector</h1>
        <p>Electric Arc Furnace · Depth Analysis · Phase 1 UI Demo</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ────────────────────────────────────────────────────────────────────────────
# Clickable step navigation
# ────────────────────────────────────────────────────────────────────────────
current_screen = st.session_state.current_screen
current_idx    = SCREENS.index(current_screen)

step_meta = [
    ("1", "Upload Media",      "upload_screen"),
    ("2", "Configure Models",  "config_screen"),
    ("3", "View Results",      "results_screen"),
]

nav_cols = st.columns([1, 0.02, 1, 0.02, 1])
col_positions = [0, 2, 4]

for col_pos, (num, label, screen) in zip(col_positions, step_meta):
    idx = SCREENS.index(screen)
    with nav_cols[col_pos]:
        is_done   = idx < current_idx
        is_active = idx == current_idx
        is_locked = idx > current_idx

        if is_done:
            css = "done"
            dot_color = "#4ade80"
            icon = "✓"
        elif is_active:
            css = "active"
            dot_color = "#fb923c"
            icon = "▶"
        else:
            css = "locked"
            dot_color = "#334155"
            icon = num

        # Render as a Streamlit button so it's clickable; style with CSS class
        btn_label = f"{icon}  Step {num}: {label}"
        btn_key   = f"nav_{screen}"

        # Can navigate back/to completed steps, not forward to locked ones
        can_click = not is_locked

        if can_click:
            clicked = st.button(btn_label, key=btn_key, use_container_width=True)
            if clicked:
                nav_to(screen)
                st.rerun()
        else:
            # Disabled-looking button via wrapping div
            st.markdown(
                f"<div style='padding:0.52rem 0.5rem; text-align:center; "
                f"background:rgba(30,41,59,0.4); border:1px solid rgba(100,116,139,0.15); "
                f"border-radius:8px; color:#334155; font-size:0.82rem; font-weight:500;'>"
                f"{btn_label}</div>",
                unsafe_allow_html=True,
            )

# Separator
st.markdown("<hr class='div-line'>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# SCREEN 1 — Media Selection / Upload
# ════════════════════════════════════════════════════════════════════════════
if current_screen == "upload_screen":

    st.markdown('<div class="step-pill">Step 1 — Media Selection</div>', unsafe_allow_html=True)

    col_upload, col_camera = st.columns(2, gap="large")

    # ── Left: File uploader ──────────────────────────────────────────────────
    with col_upload:
        st.markdown('<div class="card"><h3>📁 Image Upload</h3>', unsafe_allow_html=True)

        uploaded_list = st.file_uploader(
            "Drop files here or click to browse",
            type=["jpg", "jpeg", "png"],
            key="file_uploader_widget",
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_list:
            st.session_state.uploaded_files = uploaded_list
            st.session_state.uploaded_file = uploaded_list[0]
            st.session_state.source_type = "image_file"

            n = len(uploaded_list)
            st.success(f"✅ **{n} image{'s' if n > 1 else ''}** loaded")

            # Thumbnail grid (up to 3 columns)
            n_cols = min(n, 3)
            thumb_cols = st.columns(n_cols)
            for i, f in enumerate(uploaded_list):
                with thumb_cols[i % n_cols]:
                    st.image(f, caption=f.name, use_container_width=True)

            st.button("⚙️ Proceed to Configuration →", key="btn_upload_proceed",
                      on_click=lambda: nav_to("config_screen"))
        else:
            st.markdown(
                "<div class='media-placeholder'>"
                "<span style='font-size:2rem'>📂</span>"
                "<span>JPG · PNG accepted · select multiple images at once</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Right: Camera input ─────────────────────────────────────────────────
    with col_camera:
        st.markdown('<div class="card"><h3>📷 Camera Capture</h3>', unsafe_allow_html=True)

        camera_image = st.camera_input(
            "Take a photo",
            label_visibility="collapsed",
            key="camera_widget",
        )

        if camera_image is not None:
            st.session_state.uploaded_file  = camera_image
            st.session_state.uploaded_files = [camera_image]
            st.session_state.source_type    = "camera"
            st.success("✅ Image captured successfully!")
            st.button("⚙️ Proceed to Configuration →", key="btn_camera_proceed",
                      on_click=lambda: nav_to("config_screen"))

        st.markdown("</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# SCREEN 2 — Configuration
# ════════════════════════════════════════════════════════════════════════════
elif current_screen == "config_screen":

    st.markdown('<div class="step-pill">Step 2 — Model Configuration</div>', unsafe_allow_html=True)

    with st.form(key="config_form"):
        col_controls, col_preview = st.columns([1, 1], gap="large")

        # ── Left: Controls ───────────────────────────────────────────────────
        with col_controls:
            st.markdown('<div class="card"><h3>🎛️ Model Controls</h3>', unsafe_allow_html=True)

            # Detection model (RF-DETR not yet available)
            st.markdown('<p class="ctrl-label">Detection Model</p>', unsafe_allow_html=True)
            detection = "Yolo"
            st.markdown(
                "<div style='display:flex;align-items:center;gap:0.6rem;margin-bottom:0.4rem;'>"
                "<span style='background:rgba(249,115,22,0.15);border:1px solid rgba(249,115,22,0.4);"
                "border-radius:999px;padding:0.25rem 0.9rem;color:#fb923c;font-weight:600;"
                "font-size:0.82rem;'>Yolo</span>"
                "<span style='color:#475569;font-size:0.75rem;'>RF-DETR coming soon</span>"
                "</div>",
                unsafe_allow_html=True,
            )

            # Depth model (multi-select)
            st.markdown('<p class="ctrl-label">Monocular Depth Estimation</p>', unsafe_allow_html=True)
            depth_models_sel = st.multiselect(
                "Depth Models",
                options=["DA2", "DA3", "ZOE"],
                default=st.session_state.depth_models,
                label_visibility="collapsed",
            )
            if not depth_models_sel:
                st.warning("Select at least one depth model.", icon="⚠️")

            # Hardware (GPU / CPU)
            st.markdown('<p class="ctrl-label">Hardware Target</p>', unsafe_allow_html=True)
            device = st.radio(
                "Hardware",
                options=["GPU", "CPU"],
                index=["GPU", "CPU"].index(st.session_state.device),
                horizontal=True,
                label_visibility="collapsed",
            )
            if device == "GPU":
                if cuda_available():
                    st.caption("⚡ CUDA acceleration enabled")
                else:
                    st.error(
                        "No CUDA-capable GPU detected. "
                        "Inference will automatically fall back to CPU.",
                        icon="⚠️",
                    )
            else:
                st.caption("🖥️ Running on CPU — inference may be slower")

            # Confidence slider
            st.markdown('<p class="ctrl-label">Confidence Threshold</p>', unsafe_allow_html=True)
            confidence = st.slider(
                "Confidence",
                min_value=0,
                max_value=100,
                value=st.session_state.confidence,
                step=1,
                format="%d%%",
                label_visibility="collapsed",
            )

            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🚀 Run Inference", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Right: Media preview + (conditional) video range ─────────────────
        with col_preview:
            st.markdown('<div class="card"><h3>🖼️ Media Preview</h3>', unsafe_allow_html=True)

            sources = st.session_state.uploaded_files
            source = sources[0] if sources else st.session_state.uploaded_file
            if source is not None:
                try:
                    src_type = st.session_state.source_type
                    if src_type == "video_file":
                        st.video(source)
                    else:
                        st.image(source, use_container_width=True)
                        if len(sources) > 1:
                            st.caption(
                                f"Showing image 1 of {len(sources)} — "
                                "all images will be processed sequentially."
                            )
                except Exception:
                    st.markdown('<div class="media-placeholder">🖼️ Preview unavailable</div>',
                                unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="media-placeholder">'
                    '<span style="font-size:1.8rem">📂</span>'
                    '<span>No media loaded — go back to Step 1</span></div>',
                    unsafe_allow_html=True,
                )

            # Video snippet range — only shown for video files
            if is_video():
                st.markdown('<p class="ctrl-label">Video Snippet Range (seconds)</p>',
                            unsafe_allow_html=True)
                video_range = st.slider(
                    "Video range",
                    min_value=0,
                    max_value=120,
                    value=st.session_state.video_range,
                    step=1,
                    format="%ds",
                    label_visibility="collapsed",
                )
                st.caption(f"▶ Inference will run from **{video_range[0]}s** to **{video_range[1]}s**")
            else:
                video_range = st.session_state.video_range  # keep existing value unchanged
                st.markdown(
                    "<div style='margin-top:0.8rem; padding:0.6rem 0.9rem; "
                    "background:rgba(56,189,248,0.07); border:1px solid rgba(56,189,248,0.2); "
                    "border-radius:8px; color:#64748b; font-size:0.8rem;'>"
                    "📷 Image selected — video snippet range not applicable.</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("</div>", unsafe_allow_html=True)

    # Back button (outside form)
    st.markdown('<div class="btn-secondary">', unsafe_allow_html=True)
    if st.button("← Back to Upload", key="btn_back_to_upload"):
        nav_to("upload_screen")
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # ── On submit — guardrails then real inference ────────────────────────────
    if submitted:
        # ── Pre-flight checks ──────────────────────────────────────────────────
        _ok = True

        if not st.session_state.uploaded_files:
            st.error("No images uploaded. Go back to Step 1 and upload at least one image.", icon="🚫")
            _ok = False

        if _ok and st.session_state.source_type == "video_file":
            st.error(
                "Video inference is not yet supported. Please upload still images (JPG / PNG).",
                icon="🚫",
            )
            _ok = False

        if _ok and not depth_models_sel:
            st.error("Select at least one depth model.", icon="🚫")
            _ok = False

        if _ok and confidence < 5:
            st.warning(
                "Confidence threshold is very low (< 5%). "
                "Many false positives may appear in detection results.",
                icon="⚠️",
            )

        if _ok:
            st.session_state.detection_model = detection
            st.session_state.depth_models    = depth_models_sel
            st.session_state.depth_model     = depth_models_sel[0]
            st.session_state.device          = device
            st.session_state.confidence      = confidence
            st.session_state.video_range     = video_range

            uploaded_files = st.session_state.uploaded_files
            total = len(uploaded_files)

            st.markdown("<hr class='div-line'>", unsafe_allow_html=True)
            st.markdown(
                f"<div style='text-align:center;margin-bottom:0.5rem;font-size:0.9rem;"
                f"color:#94a3b8;'>Running inference on {total} image{'s' if total > 1 else ''} "
                f"× {len(depth_models_sel)} model{'s' if len(depth_models_sel) > 1 else ''}…</div>",
                unsafe_allow_html=True,
            )
            status_text  = st.empty()
            progress_bar = st.progress(0.0)

            def _cb(frac: float, msg: str):
                status_text.markdown(
                    f"<div style='text-align:center;color:#fb923c;font-weight:600;"
                    f"font-size:0.88rem;'>⏳ {msg}</div>",
                    unsafe_allow_html=True,
                )
                progress_bar.progress(min(frac, 1.0))

            results_list = []
            for i, file_obj in enumerate(uploaded_files):
                def _cb_i(frac: float, msg: str, _i: int = i):
                    _cb(
                        (_i + frac) / total,
                        f"[{_i + 1}/{total}] {msg}",
                    )

                file_obj.seek(0)
                image_bytes = file_obj.read()
                try:
                    result = run_multi_model_inference(
                        image_bytes=image_bytes,
                        depth_model_keys=depth_models_sel,
                        device_str=device,
                        confidence_threshold=confidence,
                        progress_cb=_cb_i,
                    )
                    result["_filename"] = getattr(file_obj, "name", f"image_{i + 1}")
                    results_list.append(result)
                except Exception as exc:
                    st.error(f"Inference failed on image {i + 1} ({getattr(file_obj, 'name', '')}): {exc}", icon="🚫")
                    st.stop()

            st.session_state.inference_results_list = results_list
            st.session_state.inference_results      = results_list[0] if results_list else {}
            st.session_state.current_result_idx     = 0
            st.session_state.current_screen         = "results_screen"
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# SCREEN 3 — Results
# ════════════════════════════════════════════════════════════════════════════
elif current_screen == "results_screen":

    st.markdown('<div class="step-pill">Step 3 — Results</div>', unsafe_allow_html=True)

    det  = st.session_state.detection_model
    dep  = st.session_state.depth_model
    conf = st.session_state.confidence
    dev  = st.session_state.device

    results_list = st.session_state.inference_results_list
    if not results_list:
        results_list = [st.session_state.inference_results or {}]

    n_results = len(results_list)
    idx = int(st.session_state.get("current_result_idx", 0))
    idx = max(0, min(idx, n_results - 1))

    res = results_list[idx]

    found           = res.get("detection_found", False)
    depth_val       = res.get("depth_value")
    depth_min       = res.get("depth_min")
    depth_max       = res.get("depth_max")
    det_conf        = res.get("detection_confidence")
    dep_consist     = res.get("depth_consistency")
    inf_ms          = res.get("inference_time_ms", 0)
    dev_used        = res.get("device_used", dev.lower())
    img_bytes       = res.get("annotated_image_bytes")
    filename        = res.get("_filename", f"Image {idx + 1}")
    depth_per_model = res.get("depth_per_model") or {}
    encoders        = res.get("encoders") or {"—": res.get("encoder", "—")}

    col_summary, col_output = st.columns([1, 2], gap="large")

    # ── Left: Results summary ────────────────────────────────────────────────
    with col_summary:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            f"<h3 style='text-decoration:underline; text-underline-offset:5px;'>"
            f"📊 Results — {filename}</h3>",
            unsafe_allow_html=True,
        )

        # Detection status badge
        if found:
            status_html = (
                "<span style='background:rgba(74,222,128,0.15);border:1px solid rgba(74,222,128,0.4);"
                "border-radius:999px;padding:0.2rem 0.7rem;color:#4ade80;font-weight:600;"
                "font-size:0.8rem;'>✅ Hot Heel Detected</span>"
            )
        else:
            status_html = (
                "<span style='background:rgba(239,68,68,0.15);border:1px solid rgba(239,68,68,0.4);"
                "border-radius:999px;padding:0.2rem 0.7rem;color:#f87171;font-weight:600;"
                "font-size:0.8rem;'>❌ No Detection</span>"
            )
        st.markdown(
            f"<div style='margin-bottom:0.8rem;'>{status_html}</div>",
            unsafe_allow_html=True,
        )

        range_str    = (
            f"[{depth_min:.2f}, {depth_max:.2f}] m"
            if depth_min is not None else "N/A"
        )
        det_conf_str = (
            f"{det_conf * 100:.1f}%" if det_conf is not None else "N/A"
        )
        dep_cons_str = (
            f"{dep_consist * 100:.1f}%  (spatial consistency)"
            if dep_consist is not None else "N/A"
        )

        sel_keys    = list(depth_per_model.keys())
        combo_str   = f"{det} / {', '.join(sel_keys) if sel_keys else dep}"

        def _row(label, value, accent=""):
            st.markdown(
                f"<div class='metric-row {accent}'>"
                f"<p class='metric-label'>{label}</p>"
                f"<p class='metric-value'>{value}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

        _row("Model Combo",          combo_str,             "")
        _row("Hardware",             f"{dev} ({dev_used})", "accent-purple")
        for mk, enc in encoders.items():
            _row(f"Encoder ({mk})", enc, "accent-purple")
        _row("Conf. Threshold",      f"{conf}%",            "accent-blue")
        _row("Detection Confidence", det_conf_str,          "accent-blue")
        for mk, dv in depth_per_model.items():
            dstr = f"{dv:.3f} m" if dv is not None else "N/A"
            _row(f"Depth ({mk})", dstr, "")
        _row("Depth Range",         range_str,              "")
        _row("Depth Consistency",   dep_cons_str,           "accent-blue")
        _row("Inference Time",      f"{inf_ms} ms",         "accent-green")

        st.markdown("<br>", unsafe_allow_html=True)

        if img_bytes is not None:
            st.download_button(
                label="⬇️ Download Annotated Image",
                data=img_bytes,
                file_name=f"annotated_{filename}",
                mime="image/png",
                use_container_width=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

        st.button("🔄 Start Over", key="btn_start_over", on_click=start_over, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Right: Annotated output with navigation ──────────────────────────────
    with col_output:
        st.markdown('<div class="card"><h3>🎯 Annotated Output</h3>', unsafe_allow_html=True)

        # ── Image navigation bar ─────────────────────────────────────────────
        if n_results > 1:
            nav_prev, nav_counter, nav_next = st.columns([1, 2, 1])
            with nav_prev:
                if st.button("← Prev", key="btn_prev_img", disabled=(idx == 0),
                             use_container_width=True):
                    st.session_state.current_result_idx = idx - 1
                    st.rerun()
            with nav_counter:
                st.markdown(
                    f"<div style='text-align:center;padding:0.4rem 0;"
                    f"color:#94a3b8;font-size:0.85rem;font-weight:600;'>"
                    f"Image {idx + 1} / {n_results}</div>",
                    unsafe_allow_html=True,
                )
            with nav_next:
                if st.button("Next →", key="btn_next_img", disabled=(idx == n_results - 1),
                             use_container_width=True):
                    st.session_state.current_result_idx = idx + 1
                    st.rerun()

        # ── Image display ────────────────────────────────────────────────────
        if img_bytes is not None:
            st.image(img_bytes, use_container_width=True)
            st.markdown(
                "<p class='annotated-label'>🖼️ <b>Annotated Image</b> — "
                "YOLO bounding box + metric depth at hot-heel centre.</p>",
                unsafe_allow_html=True,
            )
        elif not found:
            orig_files = st.session_state.uploaded_files
            if orig_files and idx < len(orig_files):
                orig_files[idx].seek(0)
                st.image(orig_files[idx], use_container_width=True)
            st.warning(
                "No hot heel was detected in this image. "
                "Try adjusting the confidence threshold or uploading a different image.",
                icon="⚠️",
            )
        else:
            st.info("No image available.", icon="ℹ️")

        depth_parts = " · ".join(
            f"<b style='color:#38bdf8'>{mk}: {dv:.3f}m</b>"
            for mk, dv in depth_per_model.items() if dv is not None
        ) or "not detected"
        models_label = ", ".join(sel_keys) if sel_keys else dep
        st.markdown(
            f"<div style='margin-top:0.8rem; padding:0.65rem 1rem; "
            f"background:rgba(249,115,22,0.08); border:1px solid rgba(249,115,22,0.2); "
            f"border-radius:8px; font-size:0.8rem; color:#94a3b8;'>"
            f"🔥 <b style='color:#fb923c'>{det}</b> detection · "
            f"<b style='color:#fb923c'>{models_label}</b> · "
            f"<b style='color:#a78bfa'>{dev_used}</b> · "
            f"<b style='color:#4ade80'>{inf_ms} ms</b> · "
            f"{depth_parts}"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # Aggregate statistics (only meaningful with multiple images)
    # ════════════════════════════════════════════════════════════════════════
    st.markdown("<hr class='div-line'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:1rem;font-weight:600;color:#f1f5f9;"
        "margin-bottom:0.8rem;'>📈 Aggregate Results Across All Images</div>",
        unsafe_allow_html=True,
    )

    # Collect per-model depth lists and overall timing/detection stats
    all_model_keys = sorted({
        mk
        for r in results_list
        for mk in r.get("depth_per_model", {}).keys()
    })
    depths_per_model = {
        mk: [
            r["depth_per_model"][mk]
            for r in results_list
            if r.get("depth_per_model", {}).get(mk) is not None
        ]
        for mk in all_model_keys
    }
    inf_times  = [r["inference_time_ms"]    for r in results_list if r.get("inference_time_ms") is not None]
    det_confs  = [r["detection_confidence"] for r in results_list if r.get("detection_confidence") is not None]
    n_detected = sum(1 for r in results_list if r.get("detection_found"))

    def _avg_metric(col, label, values, fmt, accent):
        with col:
            val_str = fmt.format(float(np.mean(values))) if values else "N/A"
            st.markdown(
                f"<div class='metric-row {accent}'>"
                f"<p class='metric-label'>{label}</p>"
                f"<p class='metric-value'>{val_str}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # Dynamic columns: one per model + Avg Inf Time + Avg Det Conf + Detections
    agg_cols = st.columns(len(all_model_keys) + 3)
    for ci, mk in enumerate(all_model_keys):
        _avg_metric(agg_cols[ci], f"Avg Depth ({mk})", depths_per_model[mk], "{:.3f} m", "")
    _avg_metric(agg_cols[len(all_model_keys)],     "Avg Inf. Time",       inf_times,  "{:.0f} ms", "accent-green")
    _avg_metric(agg_cols[len(all_model_keys) + 1], "Avg Det. Confidence", det_confs,  "{:.1%}",    "accent-blue")
    with agg_cols[len(all_model_keys) + 2]:
        st.markdown(
            f"<div class='metric-row accent-purple'>"
            f"<p class='metric-label'>Detections</p>"
            f"<p class='metric-value'>{n_detected} / {n_results}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── Depth histogram (0.2 m bins, grouped bars, one colour per model) ───────
    _MODEL_COLORS_HEX = {"DA2": "#f97316", "DA3": "#38bdf8", "ZOE": "#4ade80"}
    all_depths_flat = [d for depths in depths_per_model.values() for d in depths]

    if all_depths_flat:
        st.markdown(
            "<div style='font-size:0.85rem;font-weight:600;color:#94a3b8;"
            "margin:1rem 0 0.4rem 0;text-transform:uppercase;letter-spacing:0.5px;'>"
            "Depth Distribution Across Images</div>",
            unsafe_allow_html=True,
        )
        bin_min   = np.floor(min(all_depths_flat) / 0.2) * 0.2
        bin_max   = np.ceil(max(all_depths_flat)  / 0.2) * 0.2
        bin_edges = np.arange(bin_min, bin_max + 0.2 + 1e-9, 0.2)
        # Categorical labels: "2.8–3.0", "3.0–3.2", ...
        bin_labels = [f"{e:.1f}–{e + 0.2:.1f}" for e in bin_edges[:-1]]

        fig = go.Figure()
        for mk, depths in depths_per_model.items():
            counts, _ = np.histogram(depths, bins=bin_edges)
            hover_texts = [
                f"<b>{mk}</b><br>Range: {lbl}<br>Count: {c} image{'s' if c != 1 else ''}"
                for lbl, c in zip(bin_labels, counts)
            ]
            fig.add_trace(go.Bar(
                name=mk,
                x=bin_labels,
                y=counts,
                marker=dict(
                    color=_MODEL_COLORS_HEX.get(mk, "#ffffff"),
                    line=dict(color="#0a0f1e", width=1.5),
                    opacity=0.88,
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_texts,
            ))

        fig.update_layout(
            barmode="group",
            bargap=0.18,
            bargroupgap=0.06,
            plot_bgcolor="#0a0f1e",
            paper_bgcolor="#0f172a",
            font=dict(family="Inter, Segoe UI, sans-serif", color="#94a3b8", size=11),
            xaxis=dict(
                title=dict(text="Depth Range (m)", font=dict(color="#64748b", size=11)),
                tickfont=dict(color="#64748b", size=10),
                gridcolor="rgba(100,116,139,0.12)",
                linecolor="#1e293b",
                tickangle=-30,
                showgrid=False,
            ),
            yaxis=dict(
                title=dict(text="Image Count", font=dict(color="#64748b", size=11)),
                tickfont=dict(color="#64748b", size=10),
                gridcolor="rgba(100,116,139,0.12)",
                linecolor="#1e293b",
                dtick=1,
                rangemode="tozero",
            ),
            legend=dict(
                title=dict(text="Model", font=dict(color="#64748b", size=10)),
                font=dict(color="#94a3b8", size=11),
                bgcolor="rgba(30,41,59,0.9)",
                bordercolor="#334155",
                borderwidth=1,
                orientation="v",
                x=1.01,
                xanchor="left",
                y=1,
                yanchor="top",
            ),
            hoverlabel=dict(
                bgcolor="#1e293b",
                bordercolor="#334155",
                font=dict(color="#f1f5f9", size=11),
            ),
            margin=dict(l=55, r=110, t=18, b=65),
            height=310,
        )
        st.plotly_chart(fig, use_container_width=True)
