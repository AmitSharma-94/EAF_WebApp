"""
ui/styles.py
============
Global CSS injected once at app startup.
"""

import streamlit as st

_CSS = """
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
.brand-header { text-align: center; padding: 1.2rem 0 0.8rem 0; }
.brand-header h1 {
    font-size: 2.2rem; font-weight: 700; letter-spacing: -0.5px; margin: 0;
    background: linear-gradient(90deg, #fb923c, #ef4444, #f97316);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.brand-header p { color: #64748b; font-size: 0.88rem; margin: 0.3rem 0 0 0; letter-spacing: 0.3px; }

/* ── step pill badge ── */
.step-pill {
    display: inline-block;
    background: rgba(249,115,22,0.15); color: #fb923c;
    border: 1px solid rgba(249,115,22,0.4); border-radius: 999px;
    padding: 0.22rem 0.85rem; font-size: 0.75rem; font-weight: 600;
    letter-spacing: 0.6px; margin-bottom: 0.8rem; text-transform: uppercase;
}

/* ── card ── */
.card {
    background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(100, 116, 139, 0.2);
    border-radius: 14px; padding: 1.4rem; backdrop-filter: blur(8px);
}
.card h3 {
    margin-top: 0; color: #f1f5f9; font-size: 1rem; font-weight: 600;
    border-bottom: 1px solid rgba(100,116,139,0.18);
    padding-bottom: 0.5rem; margin-bottom: 1rem;
}

/* ── control label ── */
.ctrl-label {
    font-size: 0.75rem; font-weight: 600; letter-spacing: 0.5px;
    text-transform: uppercase; color: #94a3b8; margin: 0.9rem 0 0.3rem 0;
}

/* ── media placeholder ── */
.media-placeholder {
    background: rgba(10, 15, 30, 0.5); border: 2px dashed rgba(100,116,139,0.3);
    border-radius: 10px; display: flex; flex-direction: column;
    align-items: center; justify-content: center; min-height: 200px;
    color: #475569; font-size: 0.88rem; text-align: center;
    padding: 2rem; gap: 0.5rem;
}

/* ── metric row ── */
.metric-row {
    background: rgba(10,15,30,0.5); border-left: 3px solid #f97316;
    border-radius: 0 8px 8px 0; padding: 0.55rem 1rem;
    margin-bottom: 0.65rem; transition: border-color 0.2s;
}
.metric-row:hover { border-left-color: #fb923c; }
.metric-row.accent-blue   { border-left-color: #38bdf8; }
.metric-row.accent-green  { border-left-color: #4ade80; }
.metric-row.accent-purple { border-left-color: #a78bfa; }
.metric-label { font-size: 0.68rem; color: #64748b; letter-spacing: 0.6px; text-transform: uppercase; margin: 0; }
.metric-value { font-size: 1.1rem; font-weight: 700; color: #f8fafc; margin: 0.08rem 0 0 0; }

/* ── annotated label ── */
.annotated-label { color: #64748b; font-size: 0.8rem; margin-top: 0.5rem; text-align: center; }

/* ── divider ── */
.div-line { border: none; border-top: 1px solid rgba(100,116,139,0.15); margin: 0.8rem 0 1rem 0; }

/* ── Streamlit element overrides ── */
.stButton > button {
    background: linear-gradient(90deg, #f97316, #ef4444);
    color: white !important; border: none !important; border-radius: 8px !important;
    font-weight: 600 !important; letter-spacing: 0.2px;
    transition: opacity 0.2s, transform 0.1s;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }
.stButton > button:active { transform: translateY(0); }

.btn-secondary > button {
    background: rgba(30,41,59,0.8) !important;
    border: 1px solid rgba(100,116,139,0.3) !important; color: #94a3b8 !important;
}
.btn-secondary > button:hover { border-color: #f97316 !important; color: #fb923c !important; }

div[data-testid="stRadio"] > label { color: #94a3b8; font-size: 0.8rem; }
div[data-testid="stRadio"] div[role="radio"] { border-color: rgba(100,116,139,0.4); }
div[data-testid="stFileUploader"] { background: rgba(10,15,30,0.4); border-radius: 10px; }
div[data-testid="stCameraInput"] { border-radius: 10px; overflow: hidden; }
.stAlert { border-radius: 8px; }

/* hide "Press Enter to apply" on sliders */
small { display: none; }
"""


def inject_styles():
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)
