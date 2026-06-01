"""
ui/upload_screen.py
===================
Step 1 — media selection (file upload or camera capture).
"""

import streamlit as st

from inference.video import get_video_metadata
from .state import nav_to


def render():
    st.markdown('<div class="step-pill">Step 1 — Media Selection</div>', unsafe_allow_html=True)

    col_upload, col_camera = st.columns(2, gap="large")

    # ── Left: File uploader ───────────────────────────────────────────────────
    with col_upload:
        st.markdown('<div class="card"><h3>📁 Media Upload</h3>', unsafe_allow_html=True)

        uploaded_list = st.file_uploader(
            "Drop files here or click to browse",
            type=["jpg", "jpeg", "png", "mp4", "avi"],
            key="file_uploader_widget",
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_list:
            video_files = [f for f in uploaded_list if f.name.lower().endswith((".mp4", ".avi"))]
            image_files = [f for f in uploaded_list if f.name.lower().endswith((".jpg", ".jpeg", ".png"))]

            if video_files and image_files:
                st.error("Please select either a video **or** images — not both.", icon="🚫")

            elif video_files:
                if len(video_files) > 1:
                    st.warning("Multiple videos selected — only the first will be used.", icon="⚠️")
                vf = video_files[0]
                vf.seek(0)
                vbytes = vf.read()
                ext    = ".avi" if vf.name.lower().endswith(".avi") else ".mp4"
                meta   = get_video_metadata(vbytes, ext)

                st.session_state.uploaded_files   = [vf]
                st.session_state.uploaded_file    = vf
                st.session_state.source_type      = "video_file"
                st.session_state.video_metadata   = meta
                st.session_state.video_target_fps = meta["fps"]
                st.session_state.video_range      = (0, max(1, int(meta["duration"])))

                dur_str = f"{int(meta['duration'])//60}:{int(meta['duration'])%60:02d}"
                st.success(
                    f"✅ **{vf.name}** — {dur_str} @ {meta['fps']:.0f} fps · "
                    f"{meta['width']}×{meta['height']}"
                )
                vf.seek(0)
                st.video(vf)
                st.button(
                    "⚙️ Proceed to Configuration →",
                    key="btn_upload_proceed",
                    on_click=lambda: nav_to("config_screen"),
                )

            else:
                st.session_state.uploaded_files = image_files
                st.session_state.uploaded_file  = image_files[0]
                st.session_state.source_type    = "image_file"

                n = len(image_files)
                st.success(f"✅ **{n} image{'s' if n > 1 else ''}** loaded")

                n_cols     = min(n, 3)
                thumb_cols = st.columns(n_cols)
                for i, f in enumerate(image_files):
                    with thumb_cols[i % n_cols]:
                        st.image(f, caption=f.name, use_container_width=True)

                st.button(
                    "⚙️ Proceed to Configuration →",
                    key="btn_upload_proceed",
                    on_click=lambda: nav_to("config_screen"),
                )
        else:
            st.markdown(
                "<div class='media-placeholder'>"
                "<span style='font-size:2rem'>📂</span>"
                "<span>JPG · PNG · MP4 · AVI — one video <b>or</b> multiple images</span>"
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Right: Camera input ───────────────────────────────────────────────────
    with col_camera:
        st.markdown('<div class="card"><h3>📷 Camera Capture</h3>', unsafe_allow_html=True)

        camera_image = st.camera_input(
            "Take a photo",
            label_visibility="collapsed",
            key="camera_widget",
        )

        if camera_image is not None and st.session_state.source_type != "video_file":
            st.session_state.uploaded_file  = camera_image
            st.session_state.uploaded_files = [camera_image]
            st.session_state.source_type    = "camera"
            st.success("✅ Image captured successfully!")
            st.button(
                "⚙️ Proceed to Configuration →",
                key="btn_camera_proceed",
                on_click=lambda: nav_to("config_screen"),
            )

        st.markdown("</div>", unsafe_allow_html=True)
