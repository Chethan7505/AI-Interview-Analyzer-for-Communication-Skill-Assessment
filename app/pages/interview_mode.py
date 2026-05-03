"""
interview_mode.py — Mock Interview Session
==========================================
State machine: setup → ready → answering → processing → results

Async model:
  Answer submitted → job queued immediately in background thread
  Next question starts while previous answer processes
  Streamlit polls every 3s via st.rerun()

Recording: live camera only (no upload inside mock interview)
Controls: Skip / End & Analyse / Terminate
"""

import json
import sys
import time
import uuid
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.jd_cv_parser  import extract_from_upload, extract_from_text
from app.components.recorder      import render_recorder, render_tts_player, get_interview_server
from app.components.tips_panel    import render_processing_panel
from app.components.score_display import render_question_scorecard, render_session_report
from src.utils.job_queue          import get_queue, Job, JobStatus
from src.utils.question_generator import generate_questions
from src.scoring_engine           import SessionAggregator

NUM_QUESTIONS = 5


# ============================================================================
# STATE HELPERS
# ============================================================================

def _init_state() -> None:
    defaults = {
        "iv_stage":          "setup",
        "iv_session_id":     None,
        "iv_candidate_name": "",
        "iv_difficulty_val": "mix",
        "iv_q_types_val":    [],
        "iv_jd_text":        "",
        "iv_cv_text":        "",
        "iv_questions":      [],
        "iv_current_q":      0,
        "iv_job_ids":        {},   # qid → job_id
        "iv_results":        {},   # qid → result dict
        "iv_session_dir":    None,
        "iv_session_report": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset() -> None:
    keys = [k for k in st.session_state
            if k.startswith("iv_") or k.startswith("tts_")
            or k.startswith("interview_server")]
    for k in keys:
        del st.session_state[k]
    _init_state()


def _qid(idx: int) -> str:
    return f"Q{idx + 1}"


# ============================================================================
# STAGE: SETUP
# ============================================================================

def _render_setup() -> None:
    st.markdown("## 🎯 Mock Interview Setup")

    # ── Candidate name ────────────────────────────────────────────────────────
    candidate_name = st.text_input(
        "Your Name",
        placeholder="e.g. Chethan Chirag",
        help="Used to personalise your report.",
        key="iv_candidate_name_input",
    )

    st.divider()

    # ── Difficulty — widget key separate from storage key ─────────────────────
    st.markdown("#### Interview Difficulty")
    difficulty_widget = st.radio(
        "Select difficulty level",
        options=["Foundational", "Professional", "Advanced", "Comprehensive Mix"],
        index=3,
        horizontal=True,
        help=(
            "Foundational: straightforward questions with clear expected structure.\n"
            "Professional: moderate depth, real-world scenarios required.\n"
            "Advanced: high-pressure, technically demanding questions.\n"
            "Comprehensive Mix: balanced blend across all levels."
        ),
        key="iv_difficulty_widget",
    )

    # ── Question type — optional ──────────────────────────────────────────────
    st.markdown("#### Question Focus  *(optional)*")
    q_types_widget = st.multiselect(
        "Preferred question categories",
        options=["Behavioural", "Technical", "HR & Culture Fit"],
        default=[],
        placeholder="Leave blank for a balanced mix of all types",
        key="iv_q_types_widget",
    )

    st.divider()

    # ── Context inputs — all optional ─────────────────────────────────────────
    st.markdown("#### Context Inputs  *(all optional — more context = better questions)*")

    tab_jd, tab_cv, tab_kw = st.tabs(
        ["📋 Job Description", "📄 CV / Resume", "🏷️ Keywords / Tech Stack"]
    )

    jd_text = ""
    with tab_jd:
        jd_mode = st.radio("Input method", ["Upload file", "Paste text"],
                           horizontal=True, key="jd_input_type")
        if jd_mode == "Upload file":
            jd_file = st.file_uploader("Upload JD (PDF, DOCX, TXT)",
                                        type=["pdf", "docx", "txt"], key="jd_file")
            if jd_file:
                jd_text, warn = extract_from_upload(jd_file)
                if warn: st.warning(warn)
                elif jd_text: st.success(f"✓ {len(jd_text):,} characters extracted")
        else:
            raw = st.text_area("Paste job description", height=180,
                               placeholder="Software Engineer — We are looking for...",
                               key="jd_paste")
            if raw.strip():
                jd_text, _ = extract_from_text(raw)

    cv_text = ""
    with tab_cv:
        cv_mode = st.radio("Input method", ["Upload file", "Paste text"],
                           horizontal=True, key="cv_input_type")
        if cv_mode == "Upload file":
            cv_file = st.file_uploader("Upload CV (PDF, DOCX, TXT)",
                                        type=["pdf", "docx", "txt"], key="cv_file")
            if cv_file:
                cv_text, warn = extract_from_upload(cv_file)
                if warn: st.warning(warn)
                elif cv_text: st.success(f"✓ {len(cv_text):,} characters extracted")
        else:
            raw = st.text_area("Paste your CV / resume", height=180,
                               placeholder="Jane Doe | Software Engineer\n...",
                               key="cv_paste")
            if raw.strip():
                cv_text, _ = extract_from_text(raw)

    keywords = []
    with tab_kw:
        st.caption("List technologies or topics to focus the questions on.")
        kw_raw = st.text_area(
            "Keywords / Tech Stack", height=120,
            placeholder="Python, FastAPI, PostgreSQL, Docker, Machine Learning...",
            key="iv_keywords",
        )
        if kw_raw:
            keywords = [k.strip() for k in kw_raw.replace(",", "\n").splitlines() if k.strip()]
            if keywords:
                st.success(
                    f"✓ {len(keywords)} keywords: {', '.join(keywords[:5])}"
                    + (f" +{len(keywords)-5} more" if len(keywords) > 5 else "")
                )

    st.divider()

    name_ok = len(candidate_name.strip()) >= 2
    if not name_ok:
        st.info("Enter your name above to continue.")

    if st.button("✅ Prepare My Interview", type="primary", disabled=not name_ok):
        difficulty_map = {
            "Foundational":      "easy",
            "Professional":      "medium",
            "Advanced":          "hard",
            "Comprehensive Mix": "mix",
        }
        type_map = {
            "Behavioural":      "behavioral",
            "Technical":        "technical",
            "HR & Culture Fit": "HR",
        }

        selected_difficulty = difficulty_map[difficulty_widget]
        selected_types      = [type_map[t] for t in q_types_widget]

        kw_context = f"Key skills: {', '.join(keywords)}" if keywords else ""
        jd_final   = jd_text  or kw_context or "General software engineering role"
        cv_final   = cv_text  or kw_context or "Candidate with software engineering background"

        # Store to non-widget keys
        st.session_state["iv_candidate_name"] = candidate_name.strip()
        st.session_state["iv_difficulty_val"] = selected_difficulty
        st.session_state["iv_q_types_val"]    = selected_types
        st.session_state["iv_jd_text"]        = jd_final
        st.session_state["iv_cv_text"]        = cv_final

        with st.spinner("Generating your personalised questions..."):
            try:
                questions = generate_questions(
                    jd_final, cv_final,
                    difficulty=selected_difficulty,
                    question_types=selected_types or None,
                )
                session_id = str(uuid.uuid4())[:8]
                st.session_state["iv_questions"]   = questions
                st.session_state["iv_session_id"]  = session_id
                st.session_state["iv_session_dir"] = str(
                    PROJECT_ROOT / "output" / "sessions" / session_id
                )
                st.session_state["iv_stage"] = "ready"
                st.rerun()
            except Exception as e:
                st.error(f"Question generation failed: {e}")


# ============================================================================
# STAGE: READY
# ============================================================================

def _render_ready() -> None:
    name = st.session_state.get("iv_candidate_name", "Candidate")
    st.markdown(f"## ✅ Ready, {name}")
    st.markdown(
        f"Your **{len(st.session_state['iv_questions'])} interview questions** "
        f"have been prepared. Each question is revealed one at a time — "
        f"you will not see them in advance."
    )

    source = st.session_state["iv_questions"][0].get("source", "unknown")
    source_label = {
        "groq":       "AI-personalised based on your inputs (Groq)",
        "gemini":     "AI-personalised based on your inputs (Gemini)",
        "rule_based": "Selected from the curated question bank",
    }.get(source, source)
    st.info(f"Question source: **{source_label}**")

    diff_label = {
        "easy":   "Foundational",
        "medium": "Professional",
        "hard":   "Advanced",
        "mix":    "Comprehensive Mix",
    }.get(st.session_state.get("iv_difficulty_val", "mix"), "Comprehensive Mix")
    st.markdown(f"**Difficulty:** {diff_label}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Setup", type="secondary"):
            st.session_state["iv_stage"] = "setup"
            st.rerun()
    with col2:
        if st.button("▶️ Begin Interview", type="primary"):
            session_dir = st.session_state["iv_session_dir"]
            get_interview_server(str(Path(session_dir) / "recordings"))
            st.session_state["iv_stage"] = "answering"
            st.rerun()


# ============================================================================
# STAGE: ANSWERING — live recording only, no upload
# ============================================================================

def _render_answering() -> None:
    questions   = st.session_state["iv_questions"]
    current_idx = st.session_state["iv_current_q"]
    session_dir = st.session_state["iv_session_dir"]
    job_ids     = st.session_state["iv_job_ids"]

    # All questions answered — move to processing
    if current_idx >= len(questions):
        st.session_state["iv_stage"] = "processing"
        st.rerun()
        return

    q      = questions[current_idx]
    q_id   = _qid(current_idx)
    pq     = get_queue()
    server = get_interview_server(str(Path(session_dir) / "recordings"))

    # ── Progress bar ──────────────────────────────────────────────────────────
    st.progress(
        current_idx / NUM_QUESTIONS,
        text=f"Question {current_idx + 1} of {NUM_QUESTIONS}",
    )

    # Background job status
    if job_ids:
        with st.expander("⚙️ Background processing status", expanded=False):
            for jq, jid in job_ids.items():
                s    = pq.get_status(jid)
                icon = {"queued": "🔵", "processing": "🟡",
                        "done": "🟢", "error": "🔴"}.get(
                    s.value if s else "?", "⚪")
                st.caption(f"{icon}  {jq}: {s.value if s else 'unknown'}")

    st.divider()

    # ── Question display ──────────────────────────────────────────────────────
    types_str = " + ".join(t.title() for t in q.get("types", []))
    tlim_m    = q["time_limit_seconds"] // 60
    tlim_s    = q["time_limit_seconds"] % 60

    st.markdown(f"### Question {current_idx + 1} / {NUM_QUESTIONS}")
    st.caption(
        f"Type: **{types_str}**  ·  "
        f"Time limit: **{tlim_m}:{tlim_s:02d}**  ·  "
        f"Focus: {q.get('focus_skill', 'general')}"
    )

    st.markdown(
        f"""<div style="
            background:#161b22;border:1px solid #30363d;
            border-left:5px solid #58a6ff;border-radius:8px;
            padding:20px 24px;margin:12px 0;
            font-size:18px;color:#c9d1d9;line-height:1.6;">
            {q['question']}
        </div>""",
        unsafe_allow_html=True,
    )

    # TTS — speaks the question aloud
    render_tts_player(q["question"], q_id)
    st.caption("💡 **STAR Framework:** Situation → Task → Action → Result")

    st.divider()

    # ── Live recording only ───────────────────────────────────────────────────
    st.markdown("#### 🎥 Record Your Answer")
    st.caption(
        "The recorder below will request camera and microphone permission on first use. "
        "Press **Start Recording** when ready. "
        "The recording uploads automatically when you press Stop."
    )

    render_recorder(q_id, q["time_limit_seconds"], server)

# Check if this question's recording is saved
    from app.components.recorder import get_saved_recording, clear_recording
    received_path = get_saved_recording(q_id)
    if received_path:
        st.success(f"✅ Answer for {q_id} received — queuing for analysis.")
        clear_recording(q_id)
        _queue_and_advance(q_id, received_path, current_idx, session_dir, pq)
        return

    st.divider()

    # ── Session controls ──────────────────────────────────────────────────────
    st.markdown("#### Interview Controls")
    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button("⏭ Skip Question", use_container_width=True,
                     help="Skip this question — move to the next without recording."):
            next_idx = current_idx + 1
            if next_idx < NUM_QUESTIONS:
                st.session_state["iv_current_q"] = next_idx
            elif job_ids:
                st.session_state["iv_stage"] = "processing"
            else:
                st.warning("No answers recorded yet. Record at least one answer first.")
                return
            st.rerun()

    with c2:
        if st.button("🏁 End & Analyse", use_container_width=True,
                     help="Stop the interview here and analyse all answers recorded so far."):
            if job_ids:
                st.session_state["iv_stage"] = "processing"
                st.rerun()
            else:
                st.warning("No answers have been submitted yet. Record at least one answer.")

    with c3:
        if st.button("✖ Terminate", use_container_width=True,
                     help="Discard everything and return to the setup screen."):
            _reset()
            st.rerun()

    # Poll every 3 seconds for recording submission
    time.sleep(3)
    st.rerun()


def _queue_and_advance(q_id: str, video_path: str, current_idx: int,
                       session_dir: str, pq) -> None:
    """Queue a completed recording and advance to the next question."""
    if q_id not in st.session_state["iv_job_ids"]:
        job = Job(
            video_path=video_path,
            session_output_dir=session_dir,
            question_id=q_id,
        )
        st.session_state["iv_job_ids"][q_id] = pq.submit(job)

    next_idx = current_idx + 1
    st.session_state["iv_current_q"] = next_idx

    if next_idx >= NUM_QUESTIONS:
        st.session_state["iv_stage"] = "processing"

    st.rerun()


# ============================================================================
# STAGE: PROCESSING — waiting for background jobs
# ============================================================================

def _render_processing() -> None:
    st.markdown("## ⏳ Analysing Your Interview")

    pq        = get_queue()
    job_ids   = st.session_state["iv_job_ids"]
    questions = st.session_state["iv_questions"]

    if not job_ids:
        st.error("No answers were recorded. Please restart the session.")
        if st.button("Restart"):
            _reset()
            st.rerun()
        return

    # Build status and label dicts for the tips panel
    statuses = {q_id: pq.get_status(jid) for q_id, jid in job_ids.items()}
    labels   = {
        q_id: f"{q_id} — {questions[int(q_id[1:])-1]['question'][:55]}..."
        for q_id in job_ids
    }
    render_processing_panel(statuses, labels)

    done  = pq.count_done(list(job_ids.values()))
    total = len(job_ids)
    st.progress(done / total, text=f"{done} / {total} answers processed")

    if not pq.all_finished(list(job_ids.values())):
        time.sleep(5)
        st.rerun()
        return

    # All jobs finished — collect results
    results: dict = {}
    for q_id, jid in job_ids.items():
        result = pq.get_result(jid)
        if result:
            q_idx = int(q_id[1:]) - 1
            q_out = Path(st.session_state["iv_session_dir"]) / q_id

            # Attach pipeline dashboard PNG paths
            result["_paths"] = {
                "audio_png": str(q_out / "audio" / "audio_dashboard.png"),
                "nlp_png":   str(q_out / "nlp"   / "nlp_dashboard.png"),
                "video_png": str(q_out / "video" / "video_dashboard.png"),
                "final_png": str(q_out / "final" / f"final_score_{q_id}.png"),
            }

            # Attach answer keywords from question bank
            result["_question_keywords"] = questions[q_idx].get("answer_keywords", [])

            # Attach clean transcript from NLP output
            nlp_json = q_out / "nlp" / "nlp_results.json"
            if nlp_json.exists():
                nlp_data = json.loads(nlp_json.read_text(encoding="utf-8"))
                result["_transcript"] = nlp_data.get("clean_transcript", "")
            else:
                result["_transcript"] = ""

            results[q_id] = result
        else:
            err = pq.get_error(jid)
            st.error(f"{q_id} analysis failed: {err}")

    if not results:
        st.error("No results were produced. Check the terminal for pipeline errors.")
        return

    # Session aggregation
    result_list = [results[f"Q{i+1}"] for i in range(total) if f"Q{i+1}" in results]
    try:
        agg = SessionAggregator(
            output_dir=str(Path(st.session_state["iv_session_dir"]) / "session")
        )
        session_report = agg.aggregate(result_list)
        st.session_state["iv_results"]       = results
        st.session_state["iv_session_report"] = session_report
        st.session_state["iv_stage"]          = "results"
        st.rerun()
    except Exception as e:
        st.error(f"Session aggregation failed: {e}")


# ============================================================================
# STAGE: RESULTS
# ============================================================================

def _render_results() -> None:
    st.markdown("## 📊 Interview Results")

    questions      = st.session_state["iv_questions"]
    results        = st.session_state["iv_results"]
    session_report = st.session_state.get("iv_session_report", {})

    if session_report:
        render_session_report(session_report, list(results.values()))

    st.markdown("---")
    st.markdown("## 🔍 Per-Question Deep Dive")

    for i, q in enumerate(questions):
        q_id = _qid(i)
        if q_id not in results:
            continue
        with st.expander(f"{q_id} — {q['question'][:60]}...", expanded=(i == 0)):
            render_question_scorecard(results[q_id], q["question"], uid=q_id)

    st.divider()
    if st.button("🔄 Start New Session", type="primary"):
        _reset()
        st.rerun()


# ============================================================================
# ENTRY POINT
# ============================================================================

def render() -> None:
    _init_state()

    stage = st.session_state["iv_stage"]

    with st.sidebar:
        st.markdown("---")
        if st.button("🔄 Reset Session", key="iv_reset_btn"):
            _reset()
            st.rerun()
        if stage not in ("setup", "ready"):
            st.caption(f"Session: `{st.session_state.get('iv_session_id', '—')}`")
            st.caption(f"Stage: **{stage}**")

    if stage == "setup":
        _render_setup()
    elif stage == "ready":
        _render_ready()
    elif stage == "answering":
        _render_answering()
    elif stage == "processing":
        _render_processing()
    elif stage == "results":
        _render_results()
    else:
        st.error(f"Unknown stage: {stage!r}")
        if st.button("Reset"):
            _reset()
            st.rerun()