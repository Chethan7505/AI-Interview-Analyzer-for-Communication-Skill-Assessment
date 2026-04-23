"""
streamlit_app.py — AI Interview Analyzer
=========================================
Main entry point for the Streamlit UI.

Run with:
  streamlit run app/streamlit_app.py

Two modes accessible from sidebar:
  1. Upload Analysis  — analyse a single pre-recorded answer
  2. Mock Interview   — full 5-question session with JD/CV personalisation
"""

import sys
from pathlib import Path

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="AI Interview Analyzer",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**AI Interview Analyzer** — Communication Skill Assessment\n\n"
            "Built by Chethan Chirag M | BCA 6th Sem | MIT FGC\n\n"
            "Transparent, explainable, offline-capable. No fake AI metrics."
        )
    },
)

# ── Global dark theme injection ───────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Force dark background consistent with pipeline dashboard theme */
    .stApp { background-color: #0d1117; }
    .stSidebar { background-color: #161b22; border-right: 1px solid #30363d; }
    h1, h2, h3, h4 { color: #c9d1d9; }
    p, li, label { color: #8b949e; }
    .stButton>button {
        border-radius: 6px;
        font-weight: 600;
    }
    .stButton>button[kind="primary"] {
        background: #2ea44f;
        color: white;
        border: none;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #30363d;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 12px 0;">
            <div style="font-size: 36px;">🎤</div>
            <div style="color: #c9d1d9; font-size: 18px; font-weight: 700; margin-top: 4px;">
                AI Interview Analyzer
            </div>
            <div style="color: #8b949e; font-size: 12px; margin-top: 2px;">
                Communication Skill Assessment
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    mode = st.radio(
        "Select Mode",
        options=["📁 Upload Analysis", "🎯 Mock Interview"],
        index=0,
        help=(
            "Upload Analysis: analyse a single pre-recorded video.\n\n"
            "Mock Interview: full 5-question session with JD/CV personalisation."
        ),
    )

    st.divider()

    st.markdown(
        """
        <div style="color: #8b949e; font-size: 12px; line-height: 1.7;">
        <b style="color: #58a6ff;">Scoring System</b><br>
        🎙 Audio    ×0.30<br>
        📝 Language ×0.35<br>
        📷 Video    ×0.35<br><br>
        <b style="color: #58a6ff;">System</b><br>
        ✅ Offline capable<br>
        ✅ No paid APIs<br>
        ✅ All metrics explainable<br>
        ❌ No fake emotion detection
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Mode routing ──────────────────────────────────────────────────────────────
if "Upload" in mode:
    from app.pages.upload_mode import render
    render()
else:
    from app.pages.interview_mode import render
    render()