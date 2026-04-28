"""
tips_panel.py — Processing Tips Display
========================================
Shows rotating interview tips while pipeline jobs are processing.
100% static content — no API calls, works offline.
Tips are loaded from config/tips.json.
"""

import json
import sys
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TIPS_JSON = PROJECT_ROOT / "config" / "tips.json"

# Cache tips in module-level variable after first load
_tips_cache: list = []


def _load_tips() -> list:
    global _tips_cache
    if _tips_cache:
        return _tips_cache
    if not TIPS_JSON.exists():
        return []
    data = json.loads(TIPS_JSON.read_text(encoding="utf-8"))
    flat = []
    for cat_key, cat in data["categories"].items():
        for tip in cat["tips"]:
            flat.append({
                "category": cat["label"],
                "icon":     cat["icon"],
                "title":    tip["title"],
                "body":     tip["body"],
            })
    _tips_cache = flat
    return flat


def render_tip_card(tip: dict) -> None:
    st.markdown(
        f"""
        <div style="
            background: #161b22;
            border: 1px solid #30363d;
            border-left: 4px solid #58a6ff;
            border-radius: 8px;
            padding: 16px 20px;
            margin: 8px 0;
        ">
            <div style="color:#8b949e; font-size:12px; margin-bottom:6px;">
                {tip['icon']}  {tip['category']}
            </div>
            <div style="color:#c9d1d9; font-size:16px; font-weight:600; margin-bottom:8px;">
                {tip['title']}
            </div>
            <div style="color:#8b949e; font-size:14px; line-height:1.6;">
                {tip['body']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_processing_panel(
    job_statuses: dict,
    question_labels: dict,
    tip_index_key: str = "tip_index",
) -> None:
    """
    Render the full processing status + rotating tips panel.

    Args:
        job_statuses:    {job_id: JobStatus}
        question_labels: {job_id: "Q1 — Tell me about yourself..."}
        tip_index_key:   session_state key for tip rotation
    """
    tips = _load_tips()

    # ── Processing status ───────────────────────────────────────────────────
    st.markdown("### ⏳ Processing Your Answers")
    st.caption("Your answers are being analysed in the background. This takes 2-4 minutes per answer.")

    status_icons = {
        "queued":     ("🔵", "Queued"),
        "processing": ("🟡", "Analysing..."),
        "done":       ("🟢", "Complete"),
        "error":      ("🔴", "Error"),
    }

    for job_id, status in job_statuses.items():
        label = question_labels.get(job_id, job_id)
        status_val = status.value if hasattr(status, "value") else str(status)
        icon, text = status_icons.get(status_val, ("⚪", status_val))

        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**{label}**")
        with col2:
            st.markdown(f"{icon} {text}")

    st.divider()

    if not tips:
        return

    # Auto-rotate based on wall clock — no button needed
    # Every 9 seconds = next tip. User can also click arrows.
    cycle_seconds = 9
    auto_idx = int(time.time() / cycle_seconds) % len(tips)

    # Manual override stored in session_state
    if tip_index_key not in st.session_state:
        st.session_state[tip_index_key] = auto_idx

    # Sync to auto if no manual override in this cycle
    if st.session_state.get(f"{tip_index_key}_last_auto") != auto_idx:
        st.session_state[tip_index_key]             = auto_idx
        st.session_state[f"{tip_index_key}_last_auto"] = auto_idx

    idx = st.session_state[tip_index_key] % len(tips)

    st.markdown("### 💡 Interview Tip")
    render_tip_card(tips[idx])

    col_prev, col_next = st.columns(2)
    with col_prev:
        if st.button("← Previous", key=f"tip_prev_{tip_index_key}"):
            st.session_state[tip_index_key] = (idx - 1) % len(tips)
    with col_next:
        if st.button("Next →", key=f"tip_next_{tip_index_key}"):
            st.session_state[tip_index_key] = (idx + 1) % len(tips)

    st.caption(f"Tip {idx + 1} of {len(tips)}  ·  auto-advances every {cycle_seconds}s")