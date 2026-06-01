"""
app.py
======
Entry point for the Hot Heel Detector Streamlit app.
Wires together page config, styles, session state, navigation bar,
and the three screen modules in ui/.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from ui.state import SCREENS, init_state, nav_to
from ui.styles import inject_styles
import ui.upload_screen as upload_screen
import ui.config_screen as config_screen
import ui.results_screen as results_screen

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Hot Heel Detector",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_styles()
init_state()

# ── Branded header ────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="brand-header">
        <h1>🔥 Hot Heel Detector</h1>
        <p>Electric Arc Furnace · Depth Analysis · Phase 1 UI Demo</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Step navigation bar ───────────────────────────────────────────────────────
current_screen = st.session_state.current_screen
current_idx    = SCREENS.index(current_screen)

step_meta = [
    ("1", "Upload Media",     "upload_screen"),
    ("2", "Configure Models", "config_screen"),
    ("3", "View Results",     "results_screen"),
]

nav_cols = st.columns([1, 0.02, 1, 0.02, 1])
for col_pos, (num, label, screen) in zip([0, 2, 4], step_meta):
    idx        = SCREENS.index(screen)
    is_done    = idx < current_idx
    is_active  = idx == current_idx
    is_locked  = idx > current_idx

    if is_done:
        icon = "✓"
    elif is_active:
        icon = "▶"
    else:
        icon = num

    btn_label = f"{icon}  Step {num}: {label}"
    with nav_cols[col_pos]:
        if not is_locked:
            if st.button(btn_label, key=f"nav_{screen}", use_container_width=True):
                nav_to(screen)
                st.rerun()
        else:
            st.markdown(
                f"<div style='padding:0.52rem 0.5rem; text-align:center; "
                f"background:rgba(30,41,59,0.4); border:1px solid rgba(100,116,139,0.15); "
                f"border-radius:8px; color:#334155; font-size:0.82rem; font-weight:500;'>"
                f"{btn_label}</div>",
                unsafe_allow_html=True,
            )

st.markdown("<hr class='div-line'>", unsafe_allow_html=True)

# ── Screen routing ────────────────────────────────────────────────────────────
if current_screen == "upload_screen":
    upload_screen.render()
elif current_screen == "config_screen":
    config_screen.render()
elif current_screen == "results_screen":
    results_screen.render()
