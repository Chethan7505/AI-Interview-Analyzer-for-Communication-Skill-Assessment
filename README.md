# AI Interview Analyzer for Communication Skill Assessment

A locally run application that analyses recorded interview answers across **speech**, **language** and **on-camera behaviour**, then produces a score you can trace back to documented formulas, with rule-based feedback.

It does **not** detect emotions, confidence or personality. Where a measurement is only a proxy (for example, gaze), it is labelled as one.

> **Current status of AI features:** the hosted models named in the code have been retired (Groq `llama-3.3-70b-versatile` on 16 August 2026, Google `gemini-2.0-flash` on 1 June 2026). Until the model IDs are updated, the app uses its built-in rule-based fallback. See [AI feedback and fallback](#ai-feedback-and-fallback).

---

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [What is measured](#what-is-measured)
- [Scoring](#scoring)
- [AI feedback and fallback](#ai-feedback-and-fallback)
- [Privacy and network use](#privacy-and-network-use)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Known issues](#known-issues)
- [Roadmap](#roadmap)
- [Author](#author)

---

## Features

**Upload Analysis**

- Upload one recorded answer (`mp4`, `webm`, `mov`, `avi`).
- Get an overall score, per-dimension charts, feedback and the dashboard image from each pipeline.

**Mock Interview**

- A five-question session, optionally tailored using a job description, CV (`PDF`, `DOCX`, `TXT`) or keyword list.
- Questions are revealed one at a time and read aloud.
- Answers are recorded live in the browser and analysed in a background queue while you answer the next one.
- Skip a question, end early and analyse, or discard the session.
- A session report with ranking, consistency and trend, plus a breakdown per question.
- Static interview tips are shown while processing (no AI involved).

---

## How it works

```mermaid
flowchart LR
    V[Recorded answer] --> A[1. Audio pipeline]
    A -->|audio_results.json| N[2. NLP pipeline]
    V --> P[3. Video pipeline]
    A -->|audio_results.json| S[4. Scoring engine]
    N -->|nlp_results.json| S
    P -->|video_results.json| S
    S --> R[Scores, feedback, dashboard]
    R --> G[Session aggregator]
```

The phases run one after another and communicate through JSON files, so each can be run and tested on its own.

In Mock Interview mode, a single background worker processes answers sequentially. This avoids loading several models into memory at once on modest hardware.

---

## What is measured

### Audio

| Metric | Method |
|---|---|
| Transcript | OpenAI Whisper `small`, with word-level timestamps |
| Gross and net words per minute | Word count over speaking span, with and without pauses |
| Pauses | Gaps between words: short (0.3–1 s), medium (1–2 s), long (over 2 s) |
| Filler words | Word-boundary matching against a fixed list |
| Non-lexical fillers | Signal energy and zero-crossing rate inside pauses (reported, not scored) |
| Pitch variation | librosa `pyin`, standard deviation as a percentage of mean pitch |

### Language

| Metric | Method |
|---|---|
| Grammar | LanguageTool: `100 − 8 × errors per 100 words`, floored at 0 |
| Vocabulary | Root TTR (Guiraud's index) and lexical density, using spaCy |
| Coherence | Mean similarity of adjacent sentences, using spaCy `en_core_web_sm` |
| Content quality | Language model rating, or the rule-based fallback |

Before analysis, pure hesitation sounds (`um`, `uh`, `hmm`, `eh`, `er`) and some transcription artefacts are removed.

### Video

| Metric | Method |
|---|---|
| Face presence | Share of processed frames with a detected face (MediaPipe FaceMesh) |
| Head pose | `solvePnP` yaw and pitch, measured against the video's own average position |
| Gaze (proxy) | Iris position within the eye corners |
| Blink rate | Eye Aspect Ratio below 0.22 for at least 2 processed frames |
| Head nods | Dips in the smoothed pitch signal |
| Expression stability | Variation in smile and eyebrow geometry (mouth opening excluded) |

Every second frame is processed by default.

---

## Scoring

```
final = 0.30 × audio + 0.35 × language + 0.35 × video
```

| Audio | Weight | Language | Weight | Video | Weight |
|---|---|---|---|---|---|
| Speech rate | 0.30 | Grammar | 0.30 | Head pose | 0.25 |
| Pause quality | 0.25 | Vocabulary | 0.25 | Gaze direction | 0.20 |
| Filler control | 0.25 | Content quality | 0.25 | Face presence | 0.15 |
| Pitch variation | 0.20 | Coherence | 0.20 | Blink naturalness | 0.15 |
| | | | | Expression stability | 0.15 |
| | | | | Nod naturalness | 0.10 |

Raw values are mapped to 0–100 with piecewise-linear functions in [`src/scoring_engine.py`](src/scoring_engine.py). For example:

- **Speech rate** (net WPM): 60 → 30, 100 → 65, 140 → 100, 170 → 95, 200 → 70, 240 → 40
- **Filler rate**: up to 1% → 95, 3% → 75, 5% → 50, 8% → 25, 12% → 10
- **Blink rate** peaks at 22 per minute, and **nod rate** at 5 per minute

The weights and breakpoints are design choices informed by common interview guidance. They have **not** been validated against ratings from human interviewers.

| Score | Band |
|---|---|
| 85 and above | Excellent |
| 70 to below 85 | Good |
| 55 to below 70 | Fair |
| 40 to below 55 | Needs Improvement |
| Below 40 | Poor |

### Session score

A session is more than a plain average:

```
session score = mean of answer scores − min(standard deviation × 0.15, 5)
```

The report also gives a consistency label, the best and weakest answers, the weakest dimension, and (with four or more answers) a trend comparing the first and second halves.

---

## AI feedback and fallback

Language models are used for two things only: generating interview questions and rating answer content. Each falls back in this order:

```
Groq  →  Google Gemini  →  rule-based Python
```

| Task | With a working model | Rule-based fallback |
|---|---|---|
| Questions | Written from the job description, CV, difficulty and question type | Five questions picked from a 30-question bank by keyword match. Difficulty and type selections are ignored |
| Content quality | Model rating of the first 600 characters of the transcript | 40% grammar, 40% coherence, 20% speaking pace. It does not judge what was actually said |

All other measurements and the final feedback rules run without any language model.

To restore the hosted models, update the IDs in `src/utils/ai_client.py` and `src/utils/question_generator.py`. Check the current lists from [Groq](https://console.groq.com/docs/deprecations) and [Google](https://ai.google.dev/gemini-api/docs/deprecations) first.

---

## Privacy and network use

Video and audio are processed on your machine and are not uploaded to an AI service. Some text does leave it:

| Service | What is sent | When |
|---|---|---|
| Groq / Gemini | Up to 1,500 characters each of the job description and CV | Generating questions, with APIs enabled |
| Groq / Gemini | Up to 600 characters of the transcript, plus a few scores | Rating answers, with APIs enabled |
| Microsoft Edge TTS | The question text | Reading questions aloud |
| Google STUN server | Connection setup data | Starting the browser recorder |

Set `ENABLE_API_FALLBACK=false` to stop all Groq and Gemini requests.

Recordings and results are stored under `output/` and are not deleted automatically.

An internet connection is needed for the first run (model downloads) and for spoken questions. The analysis itself is designed to run offline after that.

---

## Tech stack

| Area | Tools |
|---|---|
| Interface | Streamlit, streamlit-webrtc, Plotly |
| Speech | OpenAI Whisper, librosa, FFmpeg, PyAV |
| Language | spaCy, LanguageTool |
| Vision | MediaPipe FaceMesh, OpenCV |
| Numerics and charts | NumPy, SciPy, Matplotlib |
| Optional services | Groq, Google Gemini, edge-tts |

---

## Getting started

### Prerequisites

- Python 3.10
- [FFmpeg](https://ffmpeg.org/download.html), available on `PATH`
- Java 17 or newer (used by LanguageTool)
- A webcam and microphone for Mock Interview mode

Developed on Windows 11 with an Intel i5-11400H, 16 GB RAM and a GTX 1650 (4 GB). Whisper uses a CUDA GPU if PyTorch can see one, and the CPU otherwise.

### Installation

```bash
git clone https://github.com/Chethan7505/AI-Interview-Analyzer-for-Communication-Skill-Assessment.git
cd AI-Interview-Analyzer-for-Communication-Skill-Assessment

conda create -n interview_ai python=3.10
conda activate interview_ai

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The first analysis also downloads the Whisper `small` model and LanguageTool, so it takes noticeably longer.

### API keys (optional)

```bash
copy .env.template .env        # Windows
cp .env.template .env          # macOS / Linux
```

```ini
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
ENABLE_API_FALLBACK=true
```

Never commit `.env`.

---

## Usage

### Web app

Run from the project root:

```bash
streamlit run app/streamlit_app.py
```

For best results, face the camera in even lighting, keep one person in frame and speak for at least 30 seconds.

### Command line

```bash
python src/audio_pipeline.py --video path/to/answer.mp4
python src/nlp_pipeline.py
python src/video_pipeline.py --video path/to/answer.mp4
python src/scoring_engine.py
```

### Output

| Run type | Location |
|---|---|
| Command line | `output/audio/`, `output/nlp/`, `output/video/`, `output/final/` |
| Upload Analysis | `output/uploads/up_<timestamp>/<question>/` |
| Mock Interview | `output/sessions/<session_id>/`, with `session/session_report.json` |
| Browser recordings | `output/recordings/` |

Each phase writes a JSON result and a PNG dashboard.

---

## Project structure

```
.
├── app/
│   ├── streamlit_app.py          # Entry point
│   ├── pages/
│   │   ├── upload_mode.py
│   │   └── interview_mode.py
│   └── components/
│       ├── recorder.py           # WebRTC recording and text-to-speech
│       ├── jd_cv_parser.py       # PDF, DOCX and text extraction
│       ├── score_display.py      # Charts and reports
│       └── tips_panel.py
├── src/
│   ├── audio_pipeline.py         # Phase 1
│   ├── nlp_pipeline.py           # Phase 2
│   ├── video_pipeline.py         # Phase 3
│   ├── scoring_engine.py         # Phase 4 and session aggregation
│   ├── pipeline_runner.py        # Runs all phases for one answer
│   └── utils/
│       ├── ai_client.py          # Feedback fallback chain
│       ├── question_generator.py
│       ├── job_queue.py          # Background worker
│       ├── file_utils.py
│       └── logger.py
├── config/
│   ├── settings.py               # Thresholds and weights
│   ├── questions.json            # 30-question bank
│   └── tips.json                 # 25 interview tips
├── notebooks/                    # Early prototypes, kept for reference
├── requirements.txt
└── .env.template
```

---

## Configuration

Most thresholds and all score weights are in [`config/settings.py`](config/settings.py), including:

- `WHISPER_MODEL_SIZE`
- `PAUSE_THRESHOLDS` and `FILLER_WORDS`
- `FRAME_SKIP`, `EAR_THRESHOLD` and the head-pose and gaze limits
- `SCORING_WEIGHTS` and the three sub-weight tables

The score breakpoints live in `src/scoring_engine.py`, and hosted model IDs in `src/utils/`.

---

## Limitations

- **Not a hiring tool.** It is for self-practice and should not be used to judge or select candidates.
- **Gaze is not eye tracking.** It only shows where the iris sits within the eye.
- **Head pose is relative.** It uses a generic 3D face model and each video's own average, so someone who looks away for the whole answer can still score well.
- **Coherence is a rough signal.** `en_core_web_sm` has no true word vectors, and short answers give unstable values.
- **Transcription errors carry through** to grammar, vocabulary and filler results, especially for technical terms and some accents.
- **Filler detection counts every match**, including legitimate uses of words such as "like" or "actually".
- **English only**, one speaker, front-facing camera.
- **Batch analysis only.** There is no live feedback while you speak.

---

## Known issues

- **Pause quality is always 70.** The scoring engine reads `wpm_pause.pauses`, but the audio pipeline saves `wpm_pause.pause_counts`.
- **The technical-term whitelist has no effect** with current `language_tool_python` releases. The code reads `offsetInContext` and `errorLength`, which are now `offset_in_context` and `error_length`, so terms such as "spaCy" may be counted as errors.
- **Skipping a question can drop later answers from the session report.** With Q2 skipped, only Q1 of Q1 and Q3 reaches the aggregator.
- **Hosted model IDs are retired**, as described [above](#ai-feedback-and-fallback).
- **Minimum-quality checks are not enforced.** `QUALITY_GATE` is defined in settings, but very short or poorly framed answers are still scored.

---

## Roadmap

- Fix the known issues above.
- Add automated tests for the scoring functions.
- Improve coherence with sentence embeddings.
- Track progress across sessions.
- Build a React and FastAPI front end.

---

## Author

**Chethan Chirag M**
BCA final-year project, MIT First Grade College, Mysuru (University of Mysore)
Guide: Shivaprasad D L, Assistant Professor

GitHub: [@Chethan7505](https://github.com/Chethan7505)
