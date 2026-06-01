"""
ui/components.py
================
Shared UI primitives used across result screens.
"""

import streamlit as st

# Hex colours per depth model — mirrors the BGR values in inference/constants.py
MODEL_COLORS_HEX = {
    "DA2": "#f97316",   # orange
    "DA3": "#38bdf8",   # sky-blue
    "ZOE": "#4ade80",   # green
}


def metric_row(label: str, value: str, accent: str = ""):
    """Render a styled metric row (label above, bold value below)."""
    st.markdown(
        f"<div class='metric-row {accent}'>"
        f"<p class='metric-label'>{label}</p>"
        f"<p class='metric-value'>{value}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
