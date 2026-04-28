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
import threading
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

    # ── Init upload state ────────────────────────────────────────────────────
    if "upload_state" not in st.session_state:
        st.session_state["upload_state"] = "idle"  # idle | running | done | error
    if "upload_result" not in st.session_state:
        st.session_state["upload_result"] = None
    if "upload_error" not in st.session_state:
        st.session_state["upload_error"] = None

    state = st.session_state["upload_state"]

    # ── If done or error — show result, offer reset ──────────────────────────
    if state == "done" and st.session_state["upload_result"]:
        result = st.session_state["upload_result"]
        st.success("✅ Analysis complete!")
        st.markdown("---")
        st.markdown(f"## 📊 Results")
        render_question_scorecard(result)
        if st.button("🔄 Analyse Another Video"):
            st.session_state["upload_state"]  = "idle"
            st.session_state["upload_result"] = None
            st.rerun()
        return

    if state == "error":
        st.error(f"Analysis failed: {st.session_state['upload_error']}")
        if st.button("🔄 Try Again"):
            st.session_state["upload_state"] = "idle"
            st.session_state["upload_error"] = None
            st.rerun()
        return

    # ── If running — show progress (polling loop) ─────────────────────────────
    if state == "running":
        tips     = _load_tips()
        start_t  = st.session_state.get("upload_start_time", time.time())
        result_h = st.session_state["upload_thread_result"]

        progress_bar = st.progress(0)
        tip_box      = st.empty()
        phase_labels = [
            "🎵 Transcribing audio (Whisper)...",
            "📝 Analysing language and grammar...",
            "📷 Analysing video and body language...",
            "🧮 Computing final scores...",
        ]
        phase_thresholds = [0, 160, 185, 205]

        while not result_h["done"]:
            elapsed  = time.time() - start_t
            pct      = min(int((elapsed / 220) * 95), 95)
            phase    = phase_labels[0]
            for i, thresh in enumerate(phase_thresholds):
                if elapsed >= thresh:
                    phase = phase_labels[i]

            progress_bar.progress(pct, text=phase)

            tip_idx = int(elapsed / 9) % len(tips) if tips else 0
            with tip_box.container():
                st.markdown("##### 💡 While you wait...")
                render_tip_card(tips[tip_idx])

            time.sleep(2)
            st.rerun()

        # Thread finished — collect result
        if result_h["error"]:
            st.session_state["upload_state"] = "error"
            st.session_state["upload_error"] = result_h["error"]
        else:
            result = result_h["result"]
            qid    = st.session_state.get("upload_question_id", "Q1")
            q_out  = Path(st.session_state["upload_session_out"]) / qid
            result["_paths"] = {
                "audio_png": str(q_out / "audio" / "audio_dashboard.png"),
                "nlp_png":   str(q_out / "nlp"   / "nlp_dashboard.png"),
                "video_png": str(q_out / "video" / "video_dashboard.png"),
                "final_png": str(q_out / "final" / f"final_score_{qid}.png"),
            }
            st.session_state["upload_state"]  = "done"
            st.session_state["upload_result"] = result

        st.rerun()
        return

    # ── Idle — show upload form ───────────────────────────────────────────────
    candidate_name = st.text_input(
        "Your Name",
        placeholder="e.g. Chethan Chirag",
        key="upload_candidate_name",
    )

    uploaded = st.file_uploader(
        "Upload interview video",
        type=["mp4", "webm", "mov", "avi"],
        help="Supported: MP4, WebM, MOV, AVI. Max recommended: 500MB.",
        key="upload_file_widget",
    )

    if uploaded is None:
        _render_upload_guide()
        return

    st.success(f"✓ File received: `{uploaded.name}` ({uploaded.size / 1024:.0f} KB)")

    question_id = st.text_input(
        "Question label (optional)",
        value="Q1",
        help="Used to label the output files.",
        key="upload_question_id_input",
    )

    if not st.button("▶️ Run Full Analysis", type="primary"):
        return

    # ── Save file to disk immediately — before any rerun ─────────────────────
    tmp_dir  = tempfile.mkdtemp(prefix="upload_")
    tmp_path = str(Path(tmp_dir) / uploaded.name)
    with open(tmp_path, "wb") as f:
        f.write(uploaded.read())

    session_out = str(
        PROJECT_ROOT / "output" / "uploads" / f"upload_{int(time.time())}"
    )

    result_holder = {"result": None, "error": None, "done": False}

    def _run():
        try:
            from src.pipeline_runner import run_full_pipeline
            result_holder["result"] = run_full_pipeline(
                video_path=tmp_path,
                question_id=question_id,
                session_output_dir=session_out,
            )
        except Exception as e:
            result_holder["error"] = str(e)
        finally:
            result_holder["done"] = True

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    # Store everything in session state — survives reruns
    st.session_state["upload_state"]         = "running"
    st.session_state["upload_thread_result"] = result_holder
    st.session_state["upload_start_time"]    = time.time()
    st.session_state["upload_question_id"]   = question_id
    st.session_state["upload_session_out"]   = session_out
    st.rerun()

    # Poll with rotating tips
    tips      = _load_tips()
    tip_idx   = 0
    phases    = [
        "🎵 Transcribing audio (Whisper)...",
        "📝 Analysing language...",
        "📷 Analysing video...",
        "🧮 Computing final scores...",
    ]
    phase_times = [0, 160, 185, 205]  # approximate seconds each phase starts
    start_time  = time.time()

    progress_bar = st.progress(0)
    status_text  = st.empty()
    tip_box      = st.empty()

    while not result_holder["done"]:
        elapsed = time.time() - start_time
        # Estimate progress based on elapsed time (total ~210s on your hardware)
        pct = min(int((elapsed / 220) * 95), 95)
        phase_label = phases[0]
        for i, t_threshold in enumerate(phase_times):
            if elapsed >= t_threshold:
                phase_label = phases[i]
        progress_bar.progress(pct, text=phase_label)

        # Rotate tips every 9 seconds
        tip_idx_current = int(elapsed / 9) % len(tips) if tips else 0
        with tip_box.container():
            st.markdown("##### 💡 While you wait...")
            render_tip_card(tips[tip_idx_current])

        time.sleep(2)
        st.rerun()  # triggers UI refresh

    if result_holder["error"]:
        progress_bar.empty()
        tip_box.empty()
        st.error(f"Analysis failed: {result_holder['error']}")
        return

    result = result_holder["result"]
    q_out  = Path(session_out) / question_id
    result["_paths"] = {
        "audio_png": str(q_out / "audio" / "audio_dashboard.png"),
        "nlp_png":   str(q_out / "nlp"   / "nlp_dashboard.png"),
        "video_png": str(q_out / "video" / "video_dashboard.png"),
        "final_png": str(q_out / "final" / f"final_score_{question_id}.png"),
    }

    progress_bar.progress(100, text="✅ Analysis complete!")
    tip_box.empty()
    time.sleep(0.5)
    progress_bar.empty()

    st.markdown("---")
    st.markdown(f"## 📊 Results — {question_id}")
    render_question_scorecard(result)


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