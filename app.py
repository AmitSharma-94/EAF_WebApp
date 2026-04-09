"""
Hot Heel Detection Streamlit App — Phase 1 (UI / No ML)
Author: AI IDE
"""

import random
import streamlit as st
from inference_runner import run_inference, cuda_available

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
    "uploaded_file": None,
    "source_type": None,       # "image_file" | "video_file" | "camera"
    "detection_model": "Yolo",
    "depth_model": "DA3",
    "device": "GPU",
    "confidence": 75,
    "video_range": (10, 25),
    "inference_time": None,
    "inference_results": None,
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
        st.markdown('<div class="card"><h3>📁 Image / Video Upload</h3>', unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Drop a file here or click to browse",
            type=["jpg", "jpeg", "png", "mp4"],
            key="file_uploader_widget",
            label_visibility="collapsed",
        )

        if uploaded is not None:
            st.session_state.uploaded_file = uploaded
            st.session_state.source_type = (
                "video_file" if uploaded.type == "video/mp4" else "image_file"
            )

            if uploaded.type.startswith("image"):
                st.image(uploaded, caption=f"📷 {uploaded.name}", use_container_width=True)
            else:
                st.video(uploaded)

            st.success(f"✅ **{uploaded.name}** loaded  ({uploaded.type})")
            st.button("⚙️ Proceed to Configuration →", key="btn_upload_proceed",
                      on_click=lambda: nav_to("config_screen"))
        else:
            st.markdown(
                "<div class='media-placeholder'>"
                "<span style='font-size:2rem'>📂</span>"
                "<span>JPG · PNG · MP4 accepted</span></div>",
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
            st.session_state.uploaded_file = camera_image
            st.session_state.source_type   = "camera"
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

            # Depth model
            st.markdown('<p class="ctrl-label">Monocular Depth Estimation</p>', unsafe_allow_html=True)
            depth = st.radio(
                "Depth Model",
                options=["DA2", "DA3", "ZOE"],
                index=["DA2", "DA3", "ZOE"].index(st.session_state.depth_model),
                horizontal=True,
                label_visibility="collapsed",
            )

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

            source = st.session_state.uploaded_file
            if source is not None:
                try:
                    src_type = st.session_state.source_type
                    if src_type == "video_file":
                        st.video(source)
                    else:
                        st.image(source, use_container_width=True)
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

        if st.session_state.uploaded_file is None:
            st.error("No file uploaded. Go back to Step 1 and upload an image.", icon="🚫")
            _ok = False

        if _ok and st.session_state.source_type == "video_file":
            st.error(
                "Video inference is not yet supported. Please upload a still image (JPG / PNG).",
                icon="🚫",
            )
            _ok = False

        if _ok and confidence < 5:
            st.warning(
                "Confidence threshold is very low (< 5%). "
                "Many false positives may appear in detection results.",
                icon="⚠️",
            )

        if _ok:
            st.session_state.detection_model = detection
            st.session_state.depth_model     = depth
            st.session_state.device          = device
            st.session_state.confidence      = confidence
            st.session_state.video_range     = video_range

            st.markdown("<hr class='div-line'>", unsafe_allow_html=True)
            st.markdown(
                "<div style='text-align:center;margin-bottom:0.5rem;font-size:0.9rem;"
                "color:#94a3b8;'>Running inference pipeline…</div>",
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
                progress_bar.progress(frac)

            file_obj = st.session_state.uploaded_file
            file_obj.seek(0)
            image_bytes = file_obj.read()

            try:
                results = run_inference(
                    image_bytes=image_bytes,
                    depth_model_key=depth,
                    device_str=device,
                    confidence_threshold=confidence,
                    progress_cb=_cb,
                )
            except Exception as exc:
                st.error(f"Inference failed: {exc}", icon="🚫")
                st.stop()

            st.session_state.inference_results = results
            st.session_state.current_screen    = "results_screen"
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# SCREEN 3 — Results
# ════════════════════════════════════════════════════════════════════════════
elif current_screen == "results_screen":

    st.markdown('<div class="step-pill">Step 3 — Results</div>', unsafe_allow_html=True)

    res  = st.session_state.inference_results or {}
    det  = st.session_state.detection_model
    dep  = st.session_state.depth_model
    conf = st.session_state.confidence
    dev  = st.session_state.device

    found       = res.get("detection_found", False)
    depth_val   = res.get("depth_value")
    depth_min   = res.get("depth_min")
    depth_max   = res.get("depth_max")
    det_conf    = res.get("detection_confidence")
    dep_consist = res.get("depth_consistency")
    inf_ms      = res.get("inference_time_ms", 0)
    dev_used    = res.get("device_used", dev.lower())
    encoder     = res.get("encoder", "—")
    img_bytes   = res.get("annotated_image_bytes")

    col_summary, col_output = st.columns([1, 2], gap="large")

    # ── Left: Results summary ────────────────────────────────────────────────
    with col_summary:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            "<h3 style='text-decoration:underline; text-underline-offset:5px;'>"
            "📊 Results Summary</h3>",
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

        depth_str    = f"{depth_val:.3f} m" if depth_val is not None else "N/A"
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

        metrics = [
            ("Model Combo",            f"{det} / {dep}",     ""),
            ("Hardware",               f"{dev} ({dev_used})", "accent-purple"),
            ("Encoder",                encoder,               "accent-purple"),
            ("Conf. Threshold",        f"{conf}%",            "accent-blue"),
            ("Detection Confidence",   det_conf_str,          "accent-blue"),
            ("Depth of Hot Heel",      depth_str,             ""),
            ("Depth Range",            range_str,             ""),
            ("Depth Consistency",      dep_cons_str,          "accent-blue"),
            ("Inference Time",         f"{inf_ms} ms",        "accent-green"),
        ]

        for label, value, accent in metrics:
            st.markdown(
                f"<div class='metric-row {accent}'>"
                f"<p class='metric-label'>{label}</p>"
                f"<p class='metric-value'>{value}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if is_video():
            v_start, v_end = st.session_state.video_range
            st.markdown(
                f"<div class='metric-row accent-blue'>"
                f"<p class='metric-label'>Video Snippet</p>"
                f"<p class='metric-value'>{v_start}s → {v_end}s</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Download button for annotated image
        if img_bytes is not None:
            st.download_button(
                label="⬇️ Download Annotated Image",
                data=img_bytes,
                file_name="annotated_depth.png",
                mime="image/png",
                use_container_width=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

        st.button("🔄 Start Over", key="btn_start_over", on_click=start_over, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Right: Annotated output ──────────────────────────────────────────────
    with col_output:
        st.markdown('<div class="card"><h3>🎯 Annotated Output</h3>', unsafe_allow_html=True)

        if img_bytes is not None:
            st.image(img_bytes, use_container_width=True)
            st.markdown(
                "<p class='annotated-label'>🖼️ <b>Annotated Image</b> — "
                "YOLO bounding box + metric depth at hot-heel centre.</p>",
                unsafe_allow_html=True,
            )
        elif not found:
            # Show original image with a warning
            file_obj = st.session_state.uploaded_file
            if file_obj is not None:
                file_obj.seek(0)
                st.image(file_obj, use_container_width=True)
            st.warning(
                "No hot heel was detected in this image. "
                "Try adjusting the confidence threshold or uploading a different image.",
                icon="⚠️",
            )
        else:
            st.info("No image available.", icon="ℹ️")

        # Info bar
        depth_display = f"{depth_val:.3f} m" if depth_val is not None else "not detected"
        st.markdown(
            f"<div style='margin-top:0.8rem; padding:0.65rem 1rem; "
            f"background:rgba(249,115,22,0.08); border:1px solid rgba(249,115,22,0.2); "
            f"border-radius:8px; font-size:0.8rem; color:#94a3b8;'>"
            f"🔥 <b style='color:#fb923c'>{det}</b> detection · "
            f"<b style='color:#fb923c'>{dep}</b> depth ({encoder}) · "
            f"<b style='color:#a78bfa'>{dev_used}</b> · "
            f"<b style='color:#4ade80'>{inf_ms} ms</b> · "
            f"depth <b style='color:#38bdf8'>{depth_display}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)
