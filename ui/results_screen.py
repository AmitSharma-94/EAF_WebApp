"""
ui/results_screen.py
====================
Step 3 — results display for both video and image inference.
"""

import csv
from datetime import datetime
import io
import os
import zipfile

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .components import MODEL_COLORS_HEX, metric_row
from .state import is_video, start_over


def _build_video_csv(vr: dict) -> bytes:
    """Return CSV bytes for a video inference result."""
    per_frame = vr.get("per_frame_results", [])
    all_mk    = sorted({mk for f in per_frame for mk in f.get("depth_per_model", {})})
    n_frames  = vr.get("total_frames_processed", 0)
    total_ms  = vr.get("inference_time_ms", 0)
    tgt_fps   = vr.get("target_fps", 0)
    s0, s1    = st.session_state.video_range
    det_confs = [f["detection_confidence"] for f in per_frame if f.get("detection_confidence") is not None]
    n_detected = sum(1 for f in per_frame if f.get("detection_found"))
    dpm = {
        mk: [f["depth_per_model"][mk] for f in per_frame if f.get("depth_per_model", {}).get(mk) is not None]
        for mk in all_mk
    }

    buf = io.StringIO()
    w   = csv.writer(buf)

    # Per-frame section
    w.writerow(["frame_index", "frame_time_s", "detection_found", "detection_confidence"]
               + [f"depth_{mk}_m" for mk in all_mk])
    for i, f in enumerate(per_frame):
        row = [
            i,
            f.get("frame_time", ""),
            f.get("detection_found", False),
            f"{f['detection_confidence']:.4f}" if f.get("detection_confidence") is not None else "",
        ] + [
            f"{f['depth_per_model'][mk]:.4f}" if f.get("depth_per_model", {}).get(mk) is not None else ""
            for mk in all_mk
        ]
        w.writerow(row)

    # Summary section
    w.writerow([])
    w.writerow(["metric", "value"])
    w.writerow(["detection_model",          st.session_state.detection_model])
    w.writerow(["depth_models",             ", ".join(all_mk)])
    w.writerow(["hardware",                 st.session_state.device])
    w.writerow(["device_used",              vr.get("device_used", "")])
    w.writerow(["confidence_threshold_pct", st.session_state.confidence])
    w.writerow(["clip_start_s",             s0])
    w.writerow(["clip_end_s",               s1])
    w.writerow(["processing_fps",           f"{tgt_fps:.1f}"])
    w.writerow(["total_frames_processed",   n_frames])
    w.writerow(["detections",               n_detected])
    w.writerow(["detection_rate_pct",       f"{100 * n_detected / n_frames:.1f}" if n_frames else ""])
    w.writerow(["avg_detection_confidence", f"{np.mean(det_confs):.4f}" if det_confs else ""])
    for mk, depths in dpm.items():
        w.writerow([f"avg_depth_{mk}_m",   f"{np.mean(depths):.4f}" if depths else ""])
        w.writerow([f"min_depth_{mk}_m",   f"{np.min(depths):.4f}"  if depths else ""])
        w.writerow([f"max_depth_{mk}_m",   f"{np.max(depths):.4f}"  if depths else ""])
        w.writerow([f"std_depth_{mk}_m",   f"{np.std(depths):.4f}"  if depths else ""])
    for mk, enc in vr.get("encoders", {}).items():
        w.writerow([f"encoder_{mk}", enc])
    w.writerow(["total_inference_time_ms",  f"{total_ms:.0f}"])

    return buf.getvalue().encode("utf-8")


def _build_image_csv(results_list: list) -> bytes:
    """Return CSV bytes for an image (or multi-image) inference result."""
    all_mk = sorted({mk for r in results_list for mk in r.get("depth_per_model", {}).keys()})

    buf = io.StringIO()
    w   = csv.writer(buf)

    # Per-image section
    w.writerow(
        ["filename", "detection_found", "detection_confidence"]
        + [f"depth_{mk}_m" for mk in all_mk]
        + ["depth_min_m", "depth_max_m", "depth_consistency", "inference_time_ms", "device_used"]
    )
    for r in results_list:
        dpm = r.get("depth_per_model") or {}
        row = [
            r.get("_filename", ""),
            r.get("detection_found", False),
            f"{r['detection_confidence']:.4f}" if r.get("detection_confidence") is not None else "",
        ] + [
            f"{dpm[mk]:.4f}" if dpm.get(mk) is not None else ""
            for mk in all_mk
        ] + [
            f"{r['depth_min']:.4f}"         if r.get("depth_min")         is not None else "",
            f"{r['depth_max']:.4f}"         if r.get("depth_max")         is not None else "",
            f"{r['depth_consistency']:.4f}" if r.get("depth_consistency") is not None else "",
            r.get("inference_time_ms", ""),
            r.get("device_used", ""),
        ]
        w.writerow(row)

    # Summary section
    n_results  = len(results_list)
    n_detected = sum(1 for r in results_list if r.get("detection_found"))
    inf_times  = [r["inference_time_ms"]    for r in results_list if r.get("inference_time_ms")    is not None]
    det_confs  = [r["detection_confidence"] for r in results_list if r.get("detection_confidence") is not None]
    dpm_all    = {
        mk: [r["depth_per_model"][mk] for r in results_list if r.get("depth_per_model", {}).get(mk) is not None]
        for mk in all_mk
    }

    w.writerow([])
    w.writerow(["metric", "value"])
    w.writerow(["detection_model",          st.session_state.detection_model])
    w.writerow(["depth_models",             ", ".join(all_mk)])
    w.writerow(["hardware",                 st.session_state.device])
    w.writerow(["confidence_threshold_pct", st.session_state.confidence])
    w.writerow(["total_images",             n_results])
    w.writerow(["detections",               n_detected])
    w.writerow(["detection_rate_pct",       f"{100 * n_detected / n_results:.1f}" if n_results else ""])
    w.writerow(["avg_detection_confidence", f"{np.mean(det_confs):.4f}" if det_confs else ""])
    for mk, depths in dpm_all.items():
        w.writerow([f"avg_depth_{mk}_m", f"{np.mean(depths):.4f}" if depths else ""])
        w.writerow([f"min_depth_{mk}_m", f"{np.min(depths):.4f}"  if depths else ""])
        w.writerow([f"max_depth_{mk}_m", f"{np.max(depths):.4f}"  if depths else ""])
        w.writerow([f"std_depth_{mk}_m", f"{np.std(depths):.4f}"  if depths else ""])
    w.writerow(["avg_inference_time_ms", f"{np.mean(inf_times):.0f}" if inf_times else ""])

    return buf.getvalue().encode("utf-8")


def _save_to_run_folder(data: bytes, dest_filename: str):
    """Save the downloaded results to a runs/date_time/ subdirectory with its original filename."""
    if "run_timestamp" not in st.session_state:
        st.session_state.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    runs_dir = os.path.join(root_dir, "runs", st.session_state.run_timestamp)
    os.makedirs(runs_dir, exist_ok=True)
    
    filepath = os.path.join(runs_dir, dest_filename)
    with open(filepath, "wb") as f:
        f.write(data)


def render():
    st.markdown('<div class="step-pill">Step 3 — Results</div>', unsafe_allow_html=True)

    if is_video():
        _render_video_results()
    else:
        _render_image_results()


# ── Video results ─────────────────────────────────────────────────────────────

def _render_video_results():
    vr        = st.session_state.video_inference_result or {}
    per_frame = vr.get("per_frame_results", [])
    vid_bytes = vr.get("annotated_video_bytes")
    encoders  = vr.get("encoders", {})
    dev_used  = vr.get("device_used", st.session_state.device.lower())
    total_ms  = vr.get("inference_time_ms", 0)
    n_frames  = vr.get("total_frames_processed", 0)
    native_fps = vr.get("native_fps", 0)
    tgt_fps   = vr.get("target_fps", native_fps)

    n_detected = sum(1 for f in per_frame if f.get("detection_found"))
    all_mk     = sorted({mk for f in per_frame for mk in f.get("depth_per_model", {})})
    dpm        = {
        mk: [f["depth_per_model"][mk] for f in per_frame
             if f.get("depth_per_model", {}).get(mk) is not None]
        for mk in all_mk
    }
    det_confs = [f["detection_confidence"] for f in per_frame if f.get("detection_confidence") is not None]
    s0, s1    = st.session_state.video_range

    det  = st.session_state.detection_model
    dep  = st.session_state.depth_model
    conf = st.session_state.confidence
    dev  = st.session_state.device

    col_summary, col_output = st.columns([1, 2], gap="large")

    with col_summary:
        st.markdown('<div class="card"><h3>📊 Video Results</h3>', unsafe_allow_html=True)
        combo_str = f"{det} / {', '.join(all_mk) if all_mk else dep}"
        metric_row("Model Combo",         combo_str,                                         "")
        metric_row("Hardware",            f"{dev} ({dev_used})",                             "accent-purple")
        for mk, enc in encoders.items():
            metric_row(f"Encoder ({mk})", enc,                                               "accent-purple")
        metric_row("Conf. Threshold",     f"{conf}%",                                        "accent-blue")
        avg_conf_str = f"{np.mean(det_confs)*100:.1f}%" if det_confs else "N/A"
        metric_row("Avg Det. Confidence", avg_conf_str,                                      "accent-blue")
        for mk, depths in dpm.items():
            avg_d = f"{np.mean(depths):.3f} m" if depths else "N/A"
            metric_row(f"Avg Depth ({mk})", avg_d,                                           "")
        range_str = f"{s0//60}:{s0%60:02d} → {s1//60}:{s1%60:02d}"
        metric_row("Clip Range",          range_str,                                         "")
        metric_row("Processing FPS",      f"{tgt_fps:.1f}",                                  "")
        metric_row("Frames Processed",    str(n_frames),                                     "accent-green")
        metric_row("Detections",          f"{n_detected} / {n_frames}",                      "accent-green")
        metric_row("Total Inf. Time",     f"{total_ms:.0f} ms",                              "accent-green")

        st.markdown("<br>", unsafe_allow_html=True)
        if vid_bytes:
            input_files = st.session_state.get("uploaded_files") or [st.session_state.get("uploaded_file")]
            input_name = input_files[0].name if input_files and input_files[0] else "annotated_video.mp4"
            if st.download_button(
                "⬇️ Download Annotated Video",
                data=vid_bytes,
                file_name="annotated_video.mp4",
                mime="video/mp4",
                use_container_width=True,
            ):
                _save_to_run_folder(vid_bytes, input_name)
        
        video_csv_data = _build_video_csv(vr)
        if st.download_button(
            "📄 Download Results CSV",
            data=video_csv_data,
            file_name="video_inference_results.csv",
            mime="text/csv",
            use_container_width=True,
        ):
            input_files = st.session_state.get("uploaded_files") or [st.session_state.get("uploaded_file")]
            input_name = input_files[0].name if input_files and input_files[0] else "video.mp4"
            base_name = os.path.splitext(input_name)[0]
            _save_to_run_folder(video_csv_data, f"{base_name}.csv")
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("🔄 Start Over", key="btn_start_over", on_click=start_over, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_output:
        st.markdown('<div class="card"><h3>🎬 Annotated Video</h3>', unsafe_allow_html=True)
        if vid_bytes:
            st.video(vid_bytes, format="video/mp4")
            st.markdown(
                "<p class='annotated-label'>🎥 <b>Annotated Video</b> — "
                "YOLO bounding box + per-model depth labels per frame.</p>",
                unsafe_allow_html=True,
            )
        else:
            st.warning("Annotated video could not be encoded. Download may still be available.", icon="⚠️")
        st.markdown("</div>", unsafe_allow_html=True)

    # Depth-over-time line chart
    st.markdown("<hr class='div-line'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.85rem;font-weight:600;color:#94a3b8;"
        "margin:1rem 0 0.4rem 0;text-transform:uppercase;letter-spacing:0.5px;'>"
        "Depth Progression Across Frames</div>",
        unsafe_allow_html=True,
    )

    has_depth = any(depths for depths in dpm.values())
    if per_frame and has_depth:
        all_times  = [f["frame_time"] for f in per_frame]
        all_y_flat = [
            v for mk in all_mk
            for v in [f["depth_per_model"].get(mk) for f in per_frame]
            if v is not None
        ]
        y_axis_range = (
            [min(all_y_flat) - 1.0, max(all_y_flat) + 0.2] if all_y_flat else None
        )

        fig = go.Figure()
        for mk in all_mk:
            y_vals = [f["depth_per_model"].get(mk) for f in per_frame]
            fig.add_trace(go.Scatter(
                x=all_times, y=y_vals, name=mk,
                mode="lines+markers", connectgaps=True,
                line=dict(color=MODEL_COLORS_HEX.get(mk, "#ffffff"), width=2),
                marker=dict(size=4, color=MODEL_COLORS_HEX.get(mk, "#ffffff")),
                hovertemplate=(
                    f"<b>{mk}</b><br>Time: %{{x:.2f}}s<br>"
                    f"Depth: %{{y:.3f}}m<extra></extra>"
                ),
            ))
        fig.update_layout(
            plot_bgcolor="#0a0f1e", paper_bgcolor="#0f172a",
            font=dict(family="Inter, Segoe UI, sans-serif", color="#94a3b8", size=11),
            xaxis=dict(
                title=dict(text="Time (seconds)", font=dict(color="#64748b", size=11)),
                tickfont=dict(color="#64748b", size=10),
                gridcolor="rgba(100,116,139,0.15)", linecolor="#1e293b", showgrid=True,
            ),
            yaxis=dict(
                title=dict(text="Depth at Hot Heel (m)", font=dict(color="#64748b", size=11)),
                tickfont=dict(color="#64748b", size=10),
                gridcolor="rgba(100,116,139,0.15)", linecolor="#1e293b",
                **({"range": y_axis_range} if y_axis_range else {"rangemode": "tozero"}),
            ),
            legend=dict(
                title=dict(text="Model", font=dict(color="#64748b", size=10)),
                font=dict(color="#94a3b8", size=11),
                bgcolor="rgba(30,41,59,0.9)", bordercolor="#334155", borderwidth=1,
                orientation="v", x=1.01, xanchor="left", y=1, yanchor="top",
            ),
            hoverlabel=dict(bgcolor="#1e293b", bordercolor="#334155", font=dict(color="#f1f5f9", size=11)),
            margin=dict(l=55, r=110, t=18, b=55), height=340,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No depth data available — hot heel was not detected in any frame.", icon="ℹ️")


# ── Image results ─────────────────────────────────────────────────────────────

def _render_image_results():
    results_list = st.session_state.inference_results_list
    if not results_list:
        results_list = [st.session_state.inference_results or {}]

    n_results = len(results_list)
    idx       = max(0, min(int(st.session_state.get("current_result_idx", 0)), n_results - 1))
    res       = results_list[idx]

    det  = st.session_state.detection_model
    dep  = st.session_state.depth_model
    conf = st.session_state.confidence
    dev  = st.session_state.device

    found           = res.get("detection_found", False)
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

    with col_summary:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            f"<h3 style='text-decoration:underline; text-underline-offset:5px;'>"
            f"📊 Results — {filename}</h3>",
            unsafe_allow_html=True,
        )

        status_html = (
            "<span style='background:rgba(74,222,128,0.15);border:1px solid rgba(74,222,128,0.4);"
            "border-radius:999px;padding:0.2rem 0.7rem;color:#4ade80;font-weight:600;"
            "font-size:0.8rem;'>✅ Hot Heel Detected</span>"
            if found else
            "<span style='background:rgba(239,68,68,0.15);border:1px solid rgba(239,68,68,0.4);"
            "border-radius:999px;padding:0.2rem 0.7rem;color:#f87171;font-weight:600;"
            "font-size:0.8rem;'>❌ No Detection</span>"
        )
        st.markdown(f"<div style='margin-bottom:0.8rem;'>{status_html}</div>", unsafe_allow_html=True)

        sel_keys     = list(depth_per_model.keys())
        combo_str    = f"{det} / {', '.join(sel_keys) if sel_keys else dep}"
        range_str    = f"[{depth_min:.2f}, {depth_max:.2f}] m" if depth_min is not None else "N/A"
        det_conf_str = f"{det_conf * 100:.1f}%" if det_conf is not None else "N/A"
        dep_cons_str = (
            f"{dep_consist * 100:.1f}%  (spatial consistency)" if dep_consist is not None else "N/A"
        )

        metric_row("Model Combo",          combo_str,             "")
        metric_row("Hardware",             f"{dev} ({dev_used})", "accent-purple")
        for mk, enc in encoders.items():
            metric_row(f"Encoder ({mk})", enc, "accent-purple")
        metric_row("Conf. Threshold",      f"{conf}%",            "accent-blue")
        metric_row("Detection Confidence", det_conf_str,          "accent-blue")
        for mk, dv in depth_per_model.items():
            dstr = f"{dv:.3f} m" if dv is not None else "N/A"
            metric_row(f"Depth ({mk})", dstr, "")
        metric_row("Depth Range",         range_str,              "")
        metric_row("Depth Consistency",   dep_cons_str,           "accent-blue")
        metric_row("Inference Time",      f"{inf_ms} ms",         "accent-green")

        st.markdown("<br>", unsafe_allow_html=True)
        if img_bytes is not None:
            if n_results > 1:
                zip_buf = io.BytesIO()
                with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for r in results_list:
                        b  = r.get("annotated_image_bytes")
                        fn = r.get("_filename", "image.jpg")
                        if b is not None:
                            zf.writestr(f"annotated_{fn}", b)
                zip_data = zip_buf.getvalue()
                if st.download_button(
                    label="⬇️ Download All Annotated Images (ZIP)",
                    data=zip_data,
                    file_name="annotated_images.zip",
                    mime="application/zip",
                    use_container_width=True,
                ):
                    _save_to_run_folder(zip_data, "annotated_images.zip")
            else:
                if st.download_button(
                    label="⬇️ Download Annotated Image",
                    data=img_bytes,
                    file_name=f"annotated_{filename}",
                    mime="image/png",
                    use_container_width=True,
                ):
                    _save_to_run_folder(img_bytes, filename)
        
        image_csv_data = _build_image_csv(results_list)
        if st.download_button(
            "📄 Download Results CSV",
            data=image_csv_data,
            file_name="image_inference_results.csv",
            mime="text/csv",
            use_container_width=True,
        ):
            first_img_name = results_list[0].get("_filename", "image.png")
            base_name = os.path.splitext(first_img_name)[0]
            _save_to_run_folder(image_csv_data, f"{base_name}.csv")
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("🔄 Start Over", key="btn_start_over", on_click=start_over, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_output:
        st.markdown('<div class="card"><h3>🎯 Annotated Output</h3>', unsafe_allow_html=True)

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

        depth_parts  = " · ".join(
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

    # Aggregate statistics + histogram
    _render_aggregate(results_list, det, dep, conf, dev)


def _render_aggregate(results_list, det, dep, conf, dev):
    st.markdown("<hr class='div-line'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:1rem;font-weight:600;color:#f1f5f9;"
        "margin-bottom:0.8rem;'>📈 Aggregate Results Across All Images</div>",
        unsafe_allow_html=True,
    )

    n_results      = len(results_list)
    all_model_keys = sorted({mk for r in results_list for mk in r.get("depth_per_model", {}).keys()})
    depths_per_model = {
        mk: [r["depth_per_model"][mk] for r in results_list
             if r.get("depth_per_model", {}).get(mk) is not None]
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

    # Depth histogram
    all_depths_flat = [d for depths in depths_per_model.values() for d in depths]
    if not all_depths_flat:
        return

    st.markdown(
        "<div style='font-size:0.85rem;font-weight:600;color:#94a3b8;"
        "margin:1rem 0 0.4rem 0;text-transform:uppercase;letter-spacing:0.5px;'>"
        "Depth Distribution Across Images</div>",
        unsafe_allow_html=True,
    )
    bin_min    = np.floor(min(all_depths_flat) / 0.2) * 0.2
    bin_max    = np.ceil(max(all_depths_flat)  / 0.2) * 0.2
    bin_edges  = np.arange(bin_min, bin_max + 0.2 + 1e-9, 0.2)
    bin_labels = [f"{e:.1f}–{e + 0.2:.1f}" for e in bin_edges[:-1]]

    fig = go.Figure()
    for mk, depths in depths_per_model.items():
        counts, _ = np.histogram(depths, bins=bin_edges)
        hover_texts = [
            f"<b>{mk}</b><br>Range: {lbl}<br>Count: {c} image{'s' if c != 1 else ''}"
            for lbl, c in zip(bin_labels, counts)
        ]
        fig.add_trace(go.Bar(
            name=mk, x=bin_labels, y=counts,
            marker=dict(
                color=MODEL_COLORS_HEX.get(mk, "#ffffff"),
                line=dict(color="#0a0f1e", width=1.5), opacity=0.88,
            ),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover_texts,
        ))

    fig.update_layout(
        barmode="group", bargap=0.18, bargroupgap=0.06,
        plot_bgcolor="#0a0f1e", paper_bgcolor="#0f172a",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#94a3b8", size=11),
        xaxis=dict(
            title=dict(text="Depth Range (m)", font=dict(color="#64748b", size=11)),
            tickfont=dict(color="#64748b", size=10),
            gridcolor="rgba(100,116,139,0.12)", linecolor="#1e293b",
            tickangle=-30, showgrid=False,
        ),
        yaxis=dict(
            title=dict(text="Image Count", font=dict(color="#64748b", size=11)),
            tickfont=dict(color="#64748b", size=10),
            gridcolor="rgba(100,116,139,0.12)", linecolor="#1e293b",
            dtick=1, rangemode="tozero",
        ),
        legend=dict(
            title=dict(text="Model", font=dict(color="#64748b", size=10)),
            font=dict(color="#94a3b8", size=11),
            bgcolor="rgba(30,41,59,0.9)", bordercolor="#334155", borderwidth=1,
            orientation="v", x=1.01, xanchor="left", y=1, yanchor="top",
        ),
        hoverlabel=dict(bgcolor="#1e293b", bordercolor="#334155", font=dict(color="#f1f5f9", size=11)),
        margin=dict(l=55, r=110, t=18, b=65), height=310,
    )
    st.plotly_chart(fig, use_container_width=True)
