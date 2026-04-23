"""
upload_mode.py — Single Video Upload Analysis
==============================================
Simple flow:
  1. User uploads a video file
  2. System runs all 4 pipeline phases
  3. Shows results with interactive charts + PNG deep dives

Used for analysing pre-recorded interview answers or practice sessions.
Does NOT use the session/multi-question architecture.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.score_display import render_question_scorecard
from app.components.tips_panel import render_tip_card, _load_tips


def render() -> None:
    st.markdown("## 📁 Upload Mode — Single Answer Analysis")
    st.markdown(
        "Upload a recorded interview answer. The system will analyse your audio, "
        "language, and video — then generate a full score report."
    )

    # ── File uploader ─────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Upload interview video",
        type=["mp4", "webm", "mov", "avi"],
        help="Supported: MP4, WebM, MOV, AVI. Max recommended: 500MB.",
    )

    if uploaded is None:
        _render_upload_guide()
        return

    st.success(f"✓ File received: `{uploaded.name}` ({uploaded.size / 1024:.0f} KB)")

    question_id = st.text_input(
        "Question label (optional)",
        value="Q1",
        help="Used to label the output files. E.g. Q1, Practice_1, Behavioral_Q2",
    )

    if not st.button("▶️ Run Full Analysis", type="primary"):
        return

    # ── Save uploaded file to temp location ───────────────────────────────────
    tmp_dir  = tempfile.mkdtemp(prefix="upload_")
    tmp_path = str(Path(tmp_dir) / uploaded.name)
    with open(tmp_path, "wb") as f:
        f.write(uploaded.read())

    session_out = str(PROJECT_ROOT / "output" / "uploads" / f"upload_{int(time.time())}")

    # ── Run pipeline ──────────────────────────────────────────────────────────
    progress = st.progress(0, text="Starting analysis...")
    status   = st.empty()
    tips_ph  = st.empty()

    tips = _load_tips()
    tip_idx = 0

    try:
        from src.pipeline_runner import run_full_pipeline

        phases = [
            (25,  "🎵 Phase 1: Analysing audio..."),
            (50,  "📝 Phase 2: Analysing language..."),
            (75,  "📷 Phase 3: Analysing video..."),
            (95,  "🧮 Phase 4: Computing scores..."),
        ]

        # We run all phases in sequence — show tips while waiting
        # Since this runs in main thread (no async here), we just show progress
        status.info(phases[0][1])
        progress.progress(5, text=phases[0][1])

        # Show a tip while pipeline runs
        if tips:
            with tips_ph.container():
                st.markdown("##### 💡 While you wait...")
                render_tip_card(tips[tip_idx % len(tips)])

        result = run_full_pipeline(
            video_path=tmp_path,
            question_id=question_id,
            session_output_dir=session_out,
        )

        # Attach PNG paths for deep dive
        q_out = Path(session_out) / question_id
        result["_paths"] = {
            "audio_png": str(q_out / "audio" / "audio_dashboard.png"),
            "nlp_png":   str(q_out / "nlp"   / "nlp_dashboard.png"),
            "video_png": str(q_out / "video" / "video_dashboard.png"),
            "final_png": str(q_out / "final" / f"final_score_{question_id}.png"),
        }

        progress.progress(100, text="✅ Analysis complete!")
        tips_ph.empty()

        st.markdown("---")
        st.markdown(f"## 📊 Results — {question_id}")
        render_question_scorecard(result)

    except Exception as e:
        progress.empty()
        tips_ph.empty()
        st.error(f"Analysis failed: {e}")
        st.exception(e)
    finally:
        # Clean up temp video (keep output JSONs and PNGs)
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass


def _render_upload_guide() -> None:
    st.markdown("---")
    st.markdown("#### How to use Upload Mode")

    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            """
            **1. Record your answer**
            Practice answering an interview question. Record using your phone, 
            webcam, or any screen recorder.
            """
        )
    with cols[1]:
        st.markdown(
            """
            **2. Upload the video**
            Upload the recorded file above. MP4 is recommended.
            Aim for 60-180 seconds per answer.
            """
        )
    with cols[2]:
        st.markdown(
            """
            **3. Get your report**
            The system analyses your audio, language, and video.
            You get a scored report with actionable feedback.
            """
        )

    st.info(
        "💡 **Tip:** Make sure your face is clearly visible and your microphone audio "
        "is clear. The system cannot analyse muffled audio or faces that are cut off."
    )