"""
ui/config_screen.py
===================
Step 2 — model configuration, video range selection, and inference dispatch.
"""

import streamlit as st

from inference.image import run_multi_model_inference
from inference.video import run_video_inference
from inference.models import cuda_available
from .state import is_video, nav_to


def render():
    st.markdown('<div class="step-pill">Step 2 — Model Configuration</div>', unsafe_allow_html=True)

    with st.form(key="config_form"):
        col_controls, col_preview = st.columns([1, 1], gap="large")

        # ── Left: Controls ────────────────────────────────────────────────────
        with col_controls:
            st.markdown('<div class="card"><h3>🎛️ Model Controls</h3>', unsafe_allow_html=True)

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

            st.markdown('<p class="ctrl-label">Monocular Depth Estimation</p>', unsafe_allow_html=True)
            depth_models_sel = st.multiselect(
                "Depth Models",
                options=["DA2", "DA3", "ZOE"],
                default=st.session_state.depth_models,
                label_visibility="collapsed",
            )
            if not depth_models_sel:
                st.warning("Select at least one depth model.", icon="⚠️")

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

            st.markdown('<p class="ctrl-label">Confidence Threshold</p>', unsafe_allow_html=True)
            confidence = st.slider(
                "Confidence",
                min_value=0, max_value=100,
                value=st.session_state.confidence,
                step=1, format="%d%%",
                label_visibility="collapsed",
            )

            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🚀 Run Inference", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Right: Media preview + video controls ─────────────────────────────
        with col_preview:
            st.markdown('<div class="card"><h3>🖼️ Media Preview</h3>', unsafe_allow_html=True)

            sources = st.session_state.uploaded_files
            source  = sources[0] if sources else st.session_state.uploaded_file
            if source is not None:
                try:
                    if st.session_state.source_type == "video_file":
                        st.video(source)
                    else:
                        st.image(source, use_container_width=True)
                        if len(sources) > 1:
                            st.caption(
                                f"Showing image 1 of {len(sources)} — "
                                "all images will be processed sequentially."
                            )
                except Exception:
                    st.markdown(
                        '<div class="media-placeholder">🖼️ Preview unavailable</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<div class="media-placeholder">'
                    '<span style="font-size:1.8rem">📂</span>'
                    '<span>No media loaded — go back to Step 1</span></div>',
                    unsafe_allow_html=True,
                )

            if is_video():
                _render_video_controls()
                video_range, target_fps_val = (
                    st.session_state._cfg_video_range,
                    st.session_state._cfg_target_fps,
                )
            else:
                video_range    = st.session_state.video_range
                target_fps_val = st.session_state.video_target_fps or 30.0
                st.markdown(
                    "<div style='margin-top:0.8rem; padding:0.6rem 0.9rem; "
                    "background:rgba(56,189,248,0.07); border:1px solid rgba(56,189,248,0.2); "
                    "border-radius:8px; color:#64748b; font-size:0.8rem;'>"
                    "📷 Image selected — video controls not applicable.</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("</div>", unsafe_allow_html=True)

    # Back button (outside form)
    st.markdown('<div class="btn-secondary">', unsafe_allow_html=True)
    if st.button("← Back to Upload", key="btn_back_to_upload"):
        nav_to("upload_screen")
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        _handle_submit(detection, depth_models_sel, device, confidence, video_range, target_fps_val)


# ── Private helpers ───────────────────────────────────────────────────────────

def _render_video_controls():
    """Render inference-range slider and FPS input; store selections in session state."""
    meta         = st.session_state.video_metadata or {}
    duration_sec = max(1, int(meta.get("duration", 60)))
    native_fps   = float(meta.get("fps", 30.0))

    saved          = st.session_state.video_range
    slider_default = (
        max(0, min(saved[0], duration_sec)),
        max(0, min(saved[1], duration_sec)),
    )
    if slider_default[0] >= slider_default[1]:
        slider_default = (0, duration_sec)

    st.markdown('<p class="ctrl-label">Inference Range</p>', unsafe_allow_html=True)
    video_range = st.slider(
        "Video range",
        min_value=0, max_value=duration_sec,
        value=slider_default, step=1,
        label_visibility="collapsed",
    )
    s0, s1 = video_range
    st.caption(
        f"▶ Processing **{s0//60}:{s0%60:02d}** → **{s1//60}:{s1%60:02d}**"
        f"  ({s1 - s0}s selected)"
    )

    st.markdown('<p class="ctrl-label">Processing FPS</p>', unsafe_allow_html=True)
    default_fps    = min(float(st.session_state.video_target_fps or native_fps), native_fps)
    target_fps_val = st.number_input(
        "Target FPS",
        min_value=1.0, max_value=max(1.0, native_fps),
        value=default_fps, step=1.0,
        label_visibility="collapsed",
    )
    est_frames = max(1, int((s1 - s0) * target_fps_val))
    st.caption(
        f"Native: **{native_fps:.0f} fps** · ~**{est_frames}** frames to process"
    )

    # Stash for use outside the form block
    st.session_state._cfg_video_range  = video_range
    st.session_state._cfg_target_fps   = target_fps_val


def _progress_bar_cb(status_text, progress_bar):
    def _cb(frac: float, msg: str):
        status_text.markdown(
            f"<div style='text-align:center;color:#fb923c;font-weight:600;"
            f"font-size:0.88rem;'>⏳ {msg}</div>",
            unsafe_allow_html=True,
        )
        progress_bar.progress(min(frac, 1.0))
    return _cb


def _handle_submit(detection, depth_models_sel, device, confidence, video_range, target_fps_val):
    ok = True

    if not st.session_state.uploaded_files:
        st.error("No media uploaded. Go back to Step 1.", icon="🚫")
        ok = False

    if ok and not depth_models_sel:
        st.error("Select at least one depth model.", icon="🚫")
        ok = False

    if ok and confidence < 5:
        st.warning(
            "Confidence threshold is very low (< 5%). "
            "Many false positives may appear in detection results.",
            icon="⚠️",
        )

    if not ok:
        return

    st.session_state.detection_model = detection
    st.session_state.depth_models    = depth_models_sel
    st.session_state.depth_model     = depth_models_sel[0]
    st.session_state.device          = device
    st.session_state.confidence      = confidence
    st.session_state.video_range     = video_range

    st.markdown("<hr class='div-line'>", unsafe_allow_html=True)
    status_text  = st.empty()
    progress_bar = st.progress(0.0)
    _cb          = _progress_bar_cb(status_text, progress_bar)

    if is_video():
        _run_video(depth_models_sel, device, confidence, video_range, target_fps_val, _cb)
    else:
        _run_images(depth_models_sel, device, confidence, _cb)


def _run_video(depth_models_sel, device, confidence, video_range, target_fps_val, _cb):
    from datetime import datetime
    st.session_state.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.session_state.video_target_fps = target_fps_val
    vf = st.session_state.uploaded_files[0]
    vf.seek(0)
    vbytes = vf.read()
    ext    = ".avi" if vf.name.lower().endswith(".avi") else ".mp4"
    s0, s1 = video_range
    n_models_str = f"{len(depth_models_sel)} model{'s' if len(depth_models_sel) > 1 else ''}"
    st.markdown(
        f"<div style='text-align:center;margin-bottom:0.5rem;font-size:0.9rem;"
        f"color:#94a3b8;'>Running video inference — {s1-s0}s @ {target_fps_val:.0f} fps"
        f" × {n_models_str}…</div>",
        unsafe_allow_html=True,
    )
    try:
        result = run_video_inference(
            video_bytes=vbytes,
            depth_model_keys=depth_models_sel,
            device_str=device,
            confidence_threshold=confidence,
            time_start=float(s0),
            time_end=float(s1),
            target_fps=target_fps_val,
            video_ext=ext,
            progress_cb=_cb,
        )
        st.session_state.video_inference_result = result
        st.session_state.current_screen         = "results_screen"
        st.rerun()
    except Exception as exc:
        st.error(f"Video inference failed: {exc}", icon="🚫")
        st.stop()


def _run_images(depth_models_sel, device, confidence, _cb):
    from datetime import datetime
    st.session_state.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uploaded_files = st.session_state.uploaded_files
    total          = len(uploaded_files)
    st.markdown(
        f"<div style='text-align:center;margin-bottom:0.5rem;font-size:0.9rem;"
        f"color:#94a3b8;'>Running inference on {total} image{'s' if total > 1 else ''} "
        f"× {len(depth_models_sel)} model{'s' if len(depth_models_sel) > 1 else ''}…</div>",
        unsafe_allow_html=True,
    )
    results_list = []
    for i, file_obj in enumerate(uploaded_files):
        def _cb_i(frac: float, msg: str, _i: int = i):
            _cb((_i + frac) / total, f"[{_i + 1}/{total}] {msg}")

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
            st.error(
                f"Inference failed on image {i + 1} ({getattr(file_obj, 'name', '')}): {exc}",
                icon="🚫",
            )
            st.stop()

    st.session_state.inference_results_list = results_list
    st.session_state.inference_results      = results_list[0] if results_list else {}
    st.session_state.current_result_idx     = 0
    st.session_state.current_screen         = "results_screen"
    st.rerun()
