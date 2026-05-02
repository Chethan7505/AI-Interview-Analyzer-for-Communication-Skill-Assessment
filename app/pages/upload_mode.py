import sys, tempfile, threading, time
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.score_display import render_question_scorecard
from app.components.tips_panel import render_tip_card, _load_tips

PHASES = [
    "Transcribing audio (Whisper)...",
    "Analysing language and grammar...",
    "Analysing video and body language...",
    "Computing final scores...",
]
STARTS = [0, 155, 180, 200]
TOTAL  = 220


def _run_pipeline(video_path, question_id, session_out, rh):
    import importlib.util, sys
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    runner_path = str(PROJECT_ROOT / "src" / "pipeline_runner.py")
    spec = importlib.util.spec_from_file_location("pipeline_runner", runner_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        rh["result"] = mod.run_full_pipeline(
            video_path=video_path,
            question_id=question_id,
            session_output_dir=session_out,
        )
    except Exception as e:
        rh["error"] = str(e)
    finally:
        rh["done"] = True


def render():
    st.markdown("## Upload Mode — Single Answer Analysis")
    st.markdown("Upload a pre-recorded interview answer for full analysis.")

    for k, v in [("up_state","idle"),("up_result",None),("up_error",None)]:
        if k not in st.session_state:
            st.session_state[k] = v

    state = st.session_state["up_state"]

    if state == "done":
        if st.session_state["up_result"]:
            st.success("Analysis complete!")
            render_question_scorecard(st.session_state["up_result"], uid="upload")
        if st.button("Analyse Another Video"):
            st.session_state["up_state"] = "idle"
            st.session_state["up_result"] = None
            st.rerun()
        return

    if state == "error":
        st.error(f"Analysis failed: {st.session_state.get('up_error', 'Unknown Error')}")
        if st.button("Try Again"):
            st.session_state["up_state"] = "idle"
            st.session_state["up_error"] = None
            st.rerun()
        return

    if state == "running":
        rh     = st.session_state["up_rh"]
        start  = st.session_state.get("up_start", time.time())
        tips   = _load_tips()
        pb     = st.progress(0)
        tipbox = st.empty()
        if not rh["done"]:
            elapsed = time.time() - start
            pct = min(int(elapsed / TOTAL * 95), 95)
            phase = PHASES[0]
            for i, s in enumerate(STARTS):
                if elapsed >= s:
                    phase = PHASES[i]
            pb.progress(pct, text=phase)
            idx = int(elapsed / 9) % len(tips) if tips else 0
            with tipbox.container():
                st.markdown("##### While you wait...")
                render_tip_card(tips[idx])
            time.sleep(2)
            st.rerun()
            return
        pb.progress(100, text="Done!")
        tipbox.empty()
        if rh["error"]:
            st.session_state["up_state"] = "error"
            st.session_state["up_error"] = rh["error"]
        else:
            result = rh["result"]
            qid = st.session_state.get("up_qid", "Q1")
            q_out = Path(st.session_state["up_out"]) / qid
            result["_paths"] = {
                "audio_png": str(q_out/"audio"/"audio_dashboard.png"),
                "nlp_png":   str(q_out/"nlp"/"nlp_dashboard.png"),
                "video_png": str(q_out/"video"/"video_dashboard.png"),
                "final_png": str(q_out/"final"/f"final_score_{qid}.png"),
            }
            st.session_state["up_state"]  = "done"
            st.session_state["up_result"] = result
        st.rerun()
        return

    st.text_input("Your Name", placeholder="e.g. Chethan Chirag", key="up_name")
    uploaded = st.file_uploader("Upload interview video",
                                type=["mp4","webm","mov","avi"], key="up_file")
    if uploaded is None:
        st.info("Upload a video file to begin.")
        return

    st.success(f"Received: {uploaded.name}  ({uploaded.size/1_048_576:.1f} MB)")
    qid = st.text_input("Question label", value="Q1", key="up_qid_w")
    if not st.button("Run Full Analysis", type="primary"):
        return

    tmp = tempfile.mkdtemp(prefix="up_")
    vpath = str(Path(tmp).resolve() / uploaded.name)
    with open(vpath, "wb") as fh:
        fh.write(uploaded.read())

    sout = str(PROJECT_ROOT / "output" / "uploads" / f"up_{int(time.time())}")
    rh = {"result": None, "error": None, "done": False}

    threading.Thread(
        target=_run_pipeline,
        args=(vpath, qid, sout, rh),
        daemon=True
    ).start()

    st.session_state["up_state"] = "running"
    st.session_state["up_rh"]    = rh
    st.session_state["up_start"] = time.time()
    st.session_state["up_qid"]   = qid
    st.session_state["up_out"]   = sout
    st.rerun()
