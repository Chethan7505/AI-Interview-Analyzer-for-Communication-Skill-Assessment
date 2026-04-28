"""
interview_mode.py — Mock Interview Session
==========================================
Full 5-question interview session with async processing.

State machine (st.session_state['iv_stage']):
  'setup'       → JD + CV upload → question generation
  'ready'       → questions ready, show briefing
  'answering'   → per-question recording loop (Q1..Q5)
  'processing'  → all answers submitted, waiting for jobs
  'results'     → session report + per-question deep dive

Async model:
  When Q1 answer is submitted → job queued immediately
  Q2 starts recording while Q1 processes in background
  Streamlit polls job status every 3s via st.rerun()
"""

import sys
import time
import uuid
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.jd_cv_parser  import extract_from_upload, extract_from_text
from app.components.recorder      import render_recorder, render_tts_player, get_recording_server
from app.components.tips_panel    import render_processing_panel
from app.components.score_display import render_question_scorecard, render_session_report
from src.utils.job_queue          import get_queue, Job, JobStatus
from src.utils.question_generator import generate_questions
from src.scoring_engine           import SessionAggregator

NUM_QUESTIONS = 5


# ============================================================================
# STATE HELPERS
# ============================================================================

def _init_state():
    defaults = {
        "iv_stage":          "setup",
        "iv_session_id":     None,
        "iv_candidate_name": "",
        "iv_jd_text":        "",
        "iv_cv_text":        "",
        "iv_questions":      [],
        "iv_current_q":      0,
        "iv_job_ids":        {},
        "iv_recordings":     {},
        "iv_results":        {},
        "iv_session_dir":    None,
        "iv_session_report": None,
        # Store derived values (not widget keys)
        "iv_difficulty_val": "mix",
        "iv_q_types_val":    [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset():
    keys = [k for k in st.session_state if k.startswith("iv_") or k.startswith("tts_")]
    for k in keys:
        del st.session_state[k]
    _init_state()


def _q_id(idx: int) -> str:
    return f"Q{idx + 1}"


# ============================================================================
# STAGE: SETUP (JD + CV input)
# ============================================================================

def _render_setup():
    st.markdown("## 🎯 Mock Interview Setup")

    # ── Candidate name ────────────────────────────────────────────────────
    candidate_name = st.text_input(
        "Your Name",
        placeholder="e.g. Chethan Chirag",
        help="Used to personalise your report.",
        key="iv_candidate_name_input",
    )

    st.divider()

    # ── Difficulty (widget key differs from storage key) ──────────────────
    st.markdown("#### Interview Difficulty")
    difficulty_widget = st.radio(
        "Select difficulty level",
        options=["Foundational", "Professional", "Advanced", "Comprehensive Mix"],
        index=3,
        horizontal=True,
        help=(
            "Foundational: straightforward with clear structure.\n"
            "Professional: moderate depth, real-world scenarios.\n"
            "Advanced: high-pressure, technically demanding.\n"
            "Comprehensive Mix: balanced blend across all levels."
        ),
        key="iv_difficulty_widget",   # widget key — never written to manually
    )

    # ── Question type (optional) ─────────────────────────────────────────
    st.markdown("#### Question Focus  *(optional)*")
    q_types_widget = st.multiselect(
        "Preferred question categories",
        options=["Behavioural", "Technical", "HR & Culture Fit"],
        default=[],
        placeholder="Leave blank for a balanced mix of all types",
        key="iv_q_types_widget",      # widget key — never written to manually
    )

    st.divider()

    # ── JD + CV + Keywords ────────────────────────────────────────────────
    st.markdown("#### Context Inputs  *(all optional — more context = better questions)*")

    tab_jd, tab_cv, tab_kw = st.tabs(
        ["📋 Job Description", "📄 CV / Resume", "🏷️ Keywords / Tech Stack"]
    )

    with tab_jd:
        jd_input_type = st.radio("Input method", ["Upload file", "Paste text"],
                                  horizontal=True, key="jd_input_type")
        jd_text = ""
        if jd_input_type == "Upload file":
            jd_file = st.file_uploader(
                "Upload JD (PDF, DOCX, TXT — up to 10MB)",
                type=["pdf", "docx", "txt"], key="jd_file",
            )
            if jd_file:
                jd_text, warn = extract_from_upload(jd_file)
                if warn: st.warning(warn)
                elif jd_text: st.success(f"✓ {len(jd_text)} characters extracted")
        else:
            jd_raw = st.text_area("Paste job description", height=180,
                                   placeholder="Software Engineer — We are looking for...",
                                   key="jd_paste")
            if jd_raw.strip():
                jd_text, _ = extract_from_text(jd_raw)

    with tab_cv:
        cv_input_type = st.radio("Input method", ["Upload file", "Paste text"],
                                  horizontal=True, key="cv_input_type")
        cv_text = ""
        if cv_input_type == "Upload file":
            cv_file = st.file_uploader(
                "Upload CV (PDF, DOCX, TXT — up to 10MB)",
                type=["pdf", "docx", "txt"], key="cv_file",
            )
            if cv_file:
                cv_text, warn = extract_from_upload(cv_file)
                if warn: st.warning(warn)
                elif cv_text: st.success(f"✓ {len(cv_text)} characters extracted")
        else:
            cv_raw = st.text_area("Paste your CV / resume", height=180,
                                   placeholder="John Doe | Software Engineer\n...",
                                   key="cv_paste")
            if cv_raw.strip():
                cv_text, _ = extract_from_text(cv_raw)

    with tab_kw:
        st.caption("List technologies or topics to focus the questions on.")
        keywords_raw = st.text_area(
            "Keywords / Tech Stack",
            height=120,
            placeholder="Python, FastAPI, PostgreSQL, Docker, Machine Learning...",
            key="iv_keywords",
        )
        keywords = [k.strip() for k in keywords_raw.replace(",", "\n").splitlines()
                    if k.strip()] if keywords_raw else []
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

        # Read from widget keys (never write back to them)
        selected_difficulty = difficulty_map[difficulty_widget]
        selected_types      = [type_map[t] for t in q_types_widget]

        keyword_context = (
            f"Key skills and technologies: {', '.join(keywords)}" if keywords else ""
        )
        jd_final = jd_text or keyword_context or "General software engineering role"
        cv_final = cv_text or keyword_context or "Candidate with software engineering background"

        # Store to non-widget keys
        st.session_state["iv_candidate_name"] = candidate_name.strip()
        st.session_state["iv_difficulty_val"] = selected_difficulty
        st.session_state["iv_q_types_val"]    = selected_types
        st.session_state["iv_jd_text"]        = jd_final
        st.session_state["iv_cv_text"]        = cv_final

        with st.spinner("Preparing your personalised questions..."):
            try:
                questions = generate_questions(
                    jd_final, cv_final,
                    difficulty=selected_difficulty,
                    question_types=selected_types or None,
                )
                st.session_state["iv_questions"]   = questions
                st.session_state["iv_session_id"]  = str(uuid.uuid4())[:8]
                st.session_state["iv_session_dir"] = str(
                    PROJECT_ROOT / "output" / "sessions" /
                    st.session_state["iv_session_id"]
                )
                st.session_state["iv_stage"] = "ready"
                st.rerun()
            except Exception as e:
                st.error(f"Question generation failed: {e}")


# ============================================================================
# STAGE: READY (briefing + questions preview)
# ============================================================================

def _render_ready():
    name = st.session_state.get("iv_candidate_name", "Candidate")
    st.markdown(f"## ✅ Ready, {name}")
    st.markdown(
        f"Your **{len(st.session_state['iv_questions'])} interview questions** "
        f"have been prepared. Each question is revealed one at a time — "
        f"questions are not shown in advance."
    )

    source = st.session_state["iv_questions"][0].get("source", "unknown")
    source_labels = {
        "groq":       "AI-personalised based on your JD and CV",
        "gemini":     "AI-personalised based on your JD and CV",
        "rule_based": "Selected from our curated question bank",
    }
    st.info(f"Question source: {source_labels.get(source, source)}")

    diff_labels = {
        "easy": "Foundational", "medium": "Professional",
        "hard": "Advanced",     "mix":    "Comprehensive Mix",
    }
    diff = st.session_state.get("iv_difficulty_val", "mix")
    st.markdown(f"**Difficulty:** {diff_labels.get(diff, diff)}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Setup", type="secondary"):
            st.session_state["iv_stage"] = "setup"
            st.rerun()
    with col2:
        if st.button("▶️ Begin Interview", type="primary"):
            session_dir = st.session_state["iv_session_dir"]
            get_recording_server(str(Path(session_dir) / "recordings"))
            st.session_state["iv_stage"] = "answering"
            st.rerun()


# ============================================================================
# STAGE: ANSWERING (per-question recording loop)
# ============================================================================

def _render_answering():
    questions   = st.session_state["iv_questions"]
    current_idx = st.session_state["iv_current_q"]
    session_dir = st.session_state["iv_session_dir"]
    job_ids     = st.session_state["iv_job_ids"]
    recordings  = st.session_state["iv_recordings"]

    if current_idx >= len(questions):
        # All questions answered — move to processing
        st.session_state["iv_stage"] = "processing"
        st.rerun()
        return

    q    = questions[current_idx]
    qid  = _q_id(current_idx)
    pq   = get_queue()
    rec_server = get_recording_server(str(Path(session_dir) / "recordings"))

    # ── Progress bar ──────────────────────────────────────────────────────────
    progress_pct = int((current_idx / NUM_QUESTIONS) * 100)
    st.progress(progress_pct, text=f"Question {current_idx + 1} of {NUM_QUESTIONS}")

    # Show processing status of previous questions
    if job_ids:
        with st.expander("⚙️ Background processing status", expanded=False):
            for jid_q, jid in job_ids.items():
                s = pq.get_status(jid)
                icon = {"queued": "🔵", "processing": "🟡", "done": "🟢", "error": "🔴"}.get(
                    s.value if s else "unknown", "⚪"
                )
                st.caption(f"{icon} {jid_q}: {s.value if s else 'unknown'}")

    st.divider()

    # ── Question display ──────────────────────────────────────────────────────
    types_label = " + ".join(t.title() for t in q.get("types", []))
    time_m = q["time_limit_seconds"] // 60
    time_s = q["time_limit_seconds"] % 60

    st.markdown(f"### Question {current_idx + 1} / {NUM_QUESTIONS}")
    st.caption(f"Type: {types_label}  ·  Time limit: {time_m}:{time_s:02d}  ·  Focus: {q.get('focus_skill', 'general')}")

    st.markdown(
        f"""
        <div style="
            background: #161b22;
            border: 1px solid #30363d;
            border-left: 5px solid #58a6ff;
            border-radius: 8px;
            padding: 20px 24px;
            margin: 12px 0;
            font-size: 18px;
            color: #c9d1d9;
            line-height: 1.6;
        ">
            {q['question']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── TTS ───────────────────────────────────────────────────────────────────
    render_tts_player(q["question"], qid)

    st.markdown("**STAR Reminder:** Situation → Task → Action → Result")

    st.divider()

    # ── Recording section ─────────────────────────────────────────────────────
    st.markdown("#### 🎥 Record Your Answer")

    col_rec, col_upload = st.tabs(["🎥 Live Recording", "📁 Upload Video"])

    with col_rec:
        st.caption(
            "Click **Start Recording**, answer the question, then click **Stop** "
            "and **Submit Answer**. The recording is sent automatically."
        )
        render_recorder(
            question_id=qid,
            time_limit_seconds=q["time_limit_seconds"],
            server_port=rec_server.port,
            height=500,
        )

        # Check if recording was received
        received_path = rec_server.check_received(qid)
        if received_path:
            st.success(f"✅ Recording received for {qid}")
            _submit_and_advance(qid, received_path, current_idx, session_dir, pq)

    with col_upload:
        st.caption("If live recording is unavailable, upload a pre-recorded video file.")
        up = st.file_uploader(
            f"Upload answer for {qid}",
            type=["mp4", "webm", "mov"],
            key=f"upload_{qid}",
        )
        if up and st.button(f"Submit uploaded answer for {qid}", key=f"submit_upload_{qid}"):
            save_path = str(Path(session_dir) / "recordings" / f"{qid}_upload.mp4")
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(up.read())
            _submit_and_advance(qid, save_path, current_idx, session_dir, pq)


def _submit_and_advance(qid, video_path, current_idx, session_dir, pq):
    """Queue the job and advance to next question."""
    if qid not in st.session_state["iv_job_ids"]:
        job = Job(
            video_path=video_path,
            session_output_dir=session_dir,
            question_id=qid,
        )
        submitted_id = pq.submit(job)
        st.session_state["iv_job_ids"][qid] = submitted_id
        st.session_state["iv_recordings"][qid] = video_path
        st.session_state["iv_current_q"] = current_idx + 1
        st.rerun()


# ============================================================================
# STAGE: PROCESSING (all submitted, waiting for completion)
# ============================================================================

def _render_processing():
    st.markdown("## ⏳ Analysing Your Interview")

    pq       = get_queue()
    job_ids  = st.session_state["iv_job_ids"]
    questions= st.session_state["iv_questions"]
    
    if not job_ids:
        st.error("No jobs found. Something went wrong — please restart.")
        if st.button("Restart"):
            _reset()
            st.rerun()
        return

    # Build status dict
    statuses = {qid: pq.get_status(jid) for qid, jid in job_ids.items()}
    q_labels = {
        qid: f"{qid} — {questions[int(qid[1:])-1]['question'][:50]}..."
        for qid in job_ids
    }

    render_processing_panel(statuses, q_labels)

    done_count = pq.count_done(list(job_ids.values()))
    total      = len(job_ids)

    st.progress(done_count / total, text=f"{done_count}/{total} answers processed")

    if pq.all_finished(list(job_ids.values())):
        # Collect results
        results = {}
        for qid, jid in job_ids.items():
            result = pq.get_result(jid)
            if result:
                q_idx = int(qid[1:]) - 1
                q     = questions[q_idx]
                q_out = Path(st.session_state["iv_session_dir"]) / qid
                result["_question_keywords"] = q.get("answer_keywords", [])
    # Also attach transcript from NLP results JSON
                nlp_json = q_out / "nlp" / "nlp_results.json"
                if nlp_json.exists():
                    import json
                    nlp_data = json.loads(nlp_json.read_text(encoding="utf-8"))
                    result["_transcript"] = nlp_data.get("clean_transcript", "")
                result["_paths"] = {
                    "audio_png": str(q_out / "audio" / "audio_dashboard.png"),
                    "nlp_png":   str(q_out / "nlp"   / "nlp_dashboard.png"),
                    "video_png": str(q_out / "video" / "video_dashboard.png"),
                    "final_png": str(q_out / "final" / f"final_score_{qid}.png"),
                }
                results[qid] = result
            else:
                err = pq.get_error(job_ids[qid])
                st.error(f"{qid} processing failed: {err}")

        if results:
            # Run session aggregator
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
    else:
        # Auto-refresh every 5 seconds
        time.sleep(5)
        st.rerun()


# ============================================================================
# STAGE: RESULTS
# ============================================================================

def _render_results():
    st.markdown("## 📊 Interview Results")

    questions      = st.session_state["iv_questions"]
    results        = st.session_state["iv_results"]
    session_report = st.session_state.get("iv_session_report", {})

    if session_report:
        render_session_report(session_report, list(results.values()))

    st.markdown("---")
    st.markdown("## 🔍 Per-Question Deep Dive")

    for i, q in enumerate(questions):
        qid = _q_id(i)
        if qid not in results:
            continue
        with st.expander(f"{qid} — {q['question'][:60]}...", expanded=(i == 0)):
            render_question_scorecard(results[qid], q["question"])

    st.divider()
    if st.button("🔄 Start New Session", type="primary"):
        _reset()
        st.rerun()


# ============================================================================
# MAIN ENTRY
# ============================================================================

def render() -> None:
    _init_state()

    stage = st.session_state["iv_stage"]

    # Sidebar reset
    with st.sidebar:
        st.markdown("---")
        if st.button("🔄 Reset Session", key="iv_reset_btn"):
            _reset()
            st.rerun()
        if stage not in ("setup", "ready"):
            st.caption(f"Session: `{st.session_state.get('iv_session_id', '—')}`")
            st.caption(f"Stage: {stage}")

    # Stage router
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
        st.error(f"Unknown stage: {stage}")
        if st.button("Reset"):
            _reset()
            st.rerun()