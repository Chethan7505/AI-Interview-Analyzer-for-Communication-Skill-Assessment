"""
config/settings.py
──────────────────
Single source of truth for ALL project-wide constants.

Rules:
    - Never hardcode paths, thresholds, or model names inside pipeline files.
    - Every tunable value lives here with a comment explaining WHY.
    - Change once → affects entire system.
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# BASE PATHS
# ─────────────────────────────────────────────────────────────────────────────

# Resolves correctly regardless of where the project folder lives on disk.
# dirname(dirname(abspath(settings.py))) = project root
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR       = os.path.join(BASE_DIR, "output")
AUDIO_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "audio")
NLP_OUTPUT_DIR   = os.path.join(OUTPUT_DIR, "nlp")
VIDEO_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "video")
FINAL_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "final")
LOGS_DIR         = os.path.join(BASE_DIR,   "logs")
DEFAULT_ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO — MODULE 1 (Extraction)
# ─────────────────────────────────────────────────────────────────────────────

AUDIO_SAMPLE_RATE = 16000  # Hz — Whisper's native rate, avoids resampling step

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO — MODULE 2 (Whisper Transcription)
# ─────────────────────────────────────────────────────────────────────────────

# small: 244M params, ~88-89% accuracy — max reliable model for 4GB VRAM
# medium risks CUDA OOM on long videos; large needs 10+ GB VRAM
WHISPER_MODEL_SIZE = "small"

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO — MODULE 3 (WPM + Pause Detection)
# ─────────────────────────────────────────────────────────────────────────────

# Tiers from speech-language pathology literature:
#   < 0.3s  → word boundary artifact, not a real pause
#   0.3–1.0 → short: breath/comma pause, acceptable
#   1.0–2.0 → medium: sentence boundary or thinking pause
#   > 2.0   → long: hesitation, always flag
PAUSE_THRESHOLDS = {
    "short":  (0.3, 1.0),
    "medium": (1.0, 2.0),
    "long":   (2.0, float("inf"))
}

# WPM benchmarks — Toastmasters International + speech therapy sources
WPM_TOO_SLOW   = 90
WPM_IDEAL_LOW  = 120
WPM_IDEAL_HIGH = 160
WPM_TOO_FAST   = 180

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO — MODULE 4 (Filler Detection — SCORING)
# ─────────────────────────────────────────────────────────────────────────────

# "so", "right", "okay", "well" excluded — too often legitimate discourse
# markers in technical explanation. See nlp_pipeline.py for cleaning policy.
FILLER_WORDS = [
    "um", "uh", "uhh", "umm",
    "like", "you know", "you know what i mean",
    "basically", "literally", "actually",
    "kind of", "sort of", "i mean",
    "hmm", "er", "ah"
]

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO — MODULE 5 (Non-Lexical Filler Detection)
# ─────────────────────────────────────────────────────────────────────────────

NONLEXICAL_ENERGY_THRESHOLD = 0.002   # Min RMS to be considered "voiced, not silence"
NONLEXICAL_ZCR_THRESHOLD    = 0.15    # Max ZCR to be considered "voiced, not noise"
NONLEXICAL_PAUSE_MARGIN_SEC = 0.05    # 50ms margin each side of pause window
NONLEXICAL_MIN_PAUSE_SEC    = 0.15    # Minimum usable pause after margin removal

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO — MODULE 6 (Pitch Analysis)
# ─────────────────────────────────────────────────────────────────────────────

PITCH_FMIN_NOTE    = "C2"    # ~65 Hz — floor of male bass voice
PITCH_FMAX_NOTE    = "C7"    # ~2093 Hz — safe ceiling above all natural speech
PITCH_FRAME_LENGTH = 2048    # 128ms window at 16kHz — good time/freq tradeoff

PITCH_VARIATION_MONOTONE = 10.0   # % coefficient of variation — below = monotone
PITCH_VARIATION_MODERATE = 20.0   # % — above = expressive

# ─────────────────────────────────────────────────────────────────────────────
# NLP — MODULE 1 (Transcript Cleaning)
# ─────────────────────────────────────────────────────────────────────────────

# ONLY pure hesitation sounds with zero semantic value.
# "like", "basically", "so" excluded — may be mid-sentence discourse markers.
# Removing them would break sentence syntax → LanguageTool flags our removals.
NLP_FILLER_PATTERNS = [
    r'\bum+\b',
    r'\buh+\b',
    r'\bhmm+\b',
    r'\beh\b',
    r'\ber\b',
]

# ─────────────────────────────────────────────────────────────────────────────
# NLP — MODULE 2 (Grammar Analysis)
# ─────────────────────────────────────────────────────────────────────────────

TECH_WHITELIST = {
    "whisper", "mediapipe", "opencv", "spacy", "groq", "llama",
    "ffmpeg", "bca", "pca", "streamlit", "fastapi", "jupyter",
    "numpy", "librosa", "pytorch", "tensorflow", "anaconda",
    "api", "nlp", "ml", "ai", "mit", "fgc", "json", "wav",
    "github", "conda", "pip", "venv", "lstm", "bert", "gpt",
    "cuda", "gpu", "cpu", "ram", "sql", "nosql", "http", "url"
}

GRAMMAR_CATEGORY_MAP = {
    "grammar": "GRAMMAR", "possible typo": "SPELLING",
    "typos": "SPELLING", "spelling": "SPELLING",
    "typography": "TYPOGRAPHY", "punctuation": "TYPOGRAPHY",
    "style": "STYLE", "plain english": "STYLE",
    "redundancy": "STYLE", "collocations": "GRAMMAR",
    "confused words": "GRAMMAR",
}

GRAMMAR_KNOWN_CATEGORIES = {"GRAMMAR", "TYPOGRAPHY", "STYLE", "SPELLING", "OTHER"}

# Score = 100 - (errors_per_100_words × 8)
# 3 errors/100w → 76 "Acceptable" | 6 errors/100w → 52 "Needs work"
GRAMMAR_PENALTY_PER_ERROR_DENSITY = 8.0

# ─────────────────────────────────────────────────────────────────────────────
# NLP — MODULE 3 (Vocabulary Scoring)
# ─────────────────────────────────────────────────────────────────────────────

VOCAB_ROOT_TTR_LOW    = 4.0
VOCAB_ROOT_TTR_MEDIUM = 6.0
VOCAB_LEX_DENSITY_LOW  = 0.40
VOCAB_LEX_DENSITY_HIGH = 0.65
VOCAB_ROOT_TTR_DISPLAY_MAX = 10.0   # Root TTR ÷ this = normalized bar chart value

# ─────────────────────────────────────────────────────────────────────────────
# NLP — MODULE 4 (Semantic Coherence)
# ─────────────────────────────────────────────────────────────────────────────

COHERENCE_DRIFT_THRESHOLD    = 0.30   # Cosine similarity below this = topic drift
COHERENCE_MIN_SENTENCE_WORDS = 5      # Shorter sentences excluded from analysis

# ─────────────────────────────────────────────────────────────────────────────
# NLP — MODULE 5 (AI Feedback via Groq)
# ─────────────────────────────────────────────────────────────────────────────

GROQ_MODEL       = "llama-3.3-70b-versatile"
GROQ_MAX_TOKENS  = 1000
GROQ_TEMPERATURE = 0.3   # Low = consistent, professional tone

# Gemini fallback model
GEMINI_MODEL = "gemini-1.5-flash"

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO — MODULE: Frame Processing
# ─────────────────────────────────────────────────────────────────────────────

# Process every Nth frame.
# 2 = halves compute time. At 30fps → 15 measurements/sec.
# Fine-grained enough for all metrics (blinks, nods, gaze, head pose).
# Increase to 3 if CPU is too slow; decrease to 1 for maximum accuracy.
FRAME_SKIP = 2

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO — MODULE B (Blink Detection via EAR)
# ─────────────────────────────────────────────────────────────────────────────

# Eye Aspect Ratio (Soukupova & Cech, 2016)
# Open eye: EAR ≈ 0.25–0.35 | Blink: EAR drops to ≈ 0.05–0.20
# 0.22 is the empirically calibrated threshold for most faces at normal resolution
EAR_THRESHOLD     = 0.22

# Minimum consecutive frames with EAR < threshold to register ONE blink.
# Prevents noise spikes from being counted as blinks.
EAR_CONSEC_FRAMES = 2

# Normal blink rate range (blinks per minute, medical literature)
BLINK_NORMAL_LOW  = 12
BLINK_NORMAL_HIGH = 20

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO — MODULE A (Head Pose Estimation)
# ─────────────────────────────────────────────────────────────────────────────

# Deviation from normalized baseline beyond this = "not forward-facing"
# ±15° is a commonly used threshold in interview assessment research
YAW_THRESHOLD   = 15.0    # degrees left/right
PITCH_THRESHOLD = 15.0    # degrees up/down

# Head pose score = (FWD_WEIGHT × forward_facing_pct) + (MOV_WEIGHT × movement_score)
# 70% on "were you looking forward" + 30% on "how steady was your head"
HEAD_POSE_FWD_WEIGHT      = 0.70
HEAD_POSE_MOVEMENT_WEIGHT = 0.30

# Normalizer for head movement score.
# (std_yaw + std_pitch) / this × 100 = movement penalty percent
# When combined std > 20°, movement score = 0 (maximum penalty)
HEAD_MOVEMENT_MAX_STD = 20.0

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO — MODULE C (Gaze Estimation — Iris Position Proxy)
# ─────────────────────────────────────────────────────────────────────────────

# Iris ratio 0.0 = fully to one side | 0.5 = centered | 1.0 = other side
# Center zone is intentionally wide: 0.35–0.65 (30% range either side of center)
# This accounts for natural eye movement while maintaining camera focus.
GAZE_CENTER_LOW  = 0.35
GAZE_CENTER_HIGH = 0.65

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO — MODULE D (Facial Geometry — Expression Stability)
# ─────────────────────────────────────────────────────────────────────────────

# Mouth corner height above lip center line = smile-like expression
# Below this threshold → not a smile
SMILE_THRESHOLD = 0.02

# Maximum combined std deviation of smile + brow scores before stability → 0
# (std_smile + std_brow) / EXPR_STABILITY_MAX_STD × 100 = instability penalty
# Calibrated so that a mildly expressive speaker scores ~70+
EXPR_STABILITY_MAX_STD = 0.10

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO — HEAD NOD DETECTION (scipy find_peaks on pitch signal)
# ─────────────────────────────────────────────────────────────────────────────

# Smoothing window for pitch signal before peak detection (frames)
# Reduces frame-level noise from MediaPipe jitter
NOD_SMOOTH_WINDOW = 5

# Minimum separation between two nods in processed frames
# At frame_skip=2, 30fps: 8 frames ≈ 0.53 seconds between nods
# Prevents single deep nod from being counted twice
NOD_MIN_DISTANCE = 8

# Minimum pitch drop in degrees to count as intentional nod
# Filters out natural micro-movements and landmark jitter
NOD_MIN_PROMINENCE = 3.0

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — SCORING ENGINE WEIGHTS (finalized in Phase 4)
# ─────────────────────────────────────────────────────────────────────────────

SCORING_WEIGHTS = {
    "audio": 0.30,
    "nlp":   0.35,
    "video": 0.35,
}
"""
config/settings.py — ADD THE FOLLOWING BLOCK TO YOUR EXISTING FILE
===================================================================

Paste this entire block at the END of your current config/settings.py.
Do NOT replace existing content — only append.

If OUTPUT_DIRS already has partial entries, replace the whole dict with this one.
"""

# ============================================================================
# SECTION 4 — SCORING ENGINE (Phase 4)
# ============================================================================

# ── Top-level dimension weights ──────────────────────────────────────────────
# These must sum to 1.0.
# Justification:
#   NLP + Video weighted equally at 0.35 — content quality AND non-verbal matter
#   equally in real interviews. Audio at 0.30 — delivery is important but
#   interviewers forgive minor pace issues more than content failures.
SCORING_WEIGHTS = {
    "audio": 0.30,
    "nlp":   0.35,
    "video": 0.35,
}

# ── Audio sub-weights (must sum to 1.0) ──────────────────────────────────────
# speech_rate (0.30): pace is the most immediately noticeable audio trait
# pause_quality (0.25): long pauses are a strong hesitation signal
# filler_control (0.25): fillers are the classic "nervous speaker" tell
# pitch_variation (0.20): expressiveness matters but is harder to control
AUDIO_SUB_WEIGHTS = {
    "speech_rate":    0.30,
    "pause_quality":  0.25,
    "filler_control": 0.25,
    "pitch_variation":0.20,
}

# ── NLP sub-weights (must sum to 1.0) ────────────────────────────────────────
# coherence (0.30): staying on-topic is the strongest content signal
# content_quality (0.25): depth/examples — what interviewers score hardest
# grammar (0.25): errors undermine credibility
# vocabulary (0.20): richness is a plus but not the primary criterion
NLP_SUB_WEIGHTS = {
    "grammar":         0.25,
    "vocabulary":      0.20,
    "coherence":       0.30,
    "content_quality": 0.25,
}

# ── Video sub-weights (must sum to 1.0) ──────────────────────────────────────
# head_pose (0.25): attentiveness signal — most consistent video metric
# gaze_direction (0.20): camera contact proxy
# expression_stability (0.15): composure signal
# face_presence (0.15): basic prerequisite
# blink_naturalness (0.15): physiological proxy (lower weight — it's a proxy)
# nod_naturalness (0.10): lowest weight — highly variable, proxy only
VIDEO_SUB_WEIGHTS = {
    "face_presence":        0.15,
    "head_pose":            0.25,
    "gaze_direction":       0.20,
    "blink_naturalness":    0.15,
    "nod_naturalness":      0.10,
    "expression_stability": 0.15,
}

# ── Output directories ────────────────────────────────────────────────────────
# BASE_DIR is already defined earlier in your settings.py.
# If not, add: BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIRS = {
    "audio": str(BASE_DIR / "output" / "audio"),
    "nlp":   str(BASE_DIR / "output" / "nlp"),
    "video": str(BASE_DIR / "output" / "video"),
    "final": str(BASE_DIR / "output" / "final"),
}

# ── Session quality gates ─────────────────────────────────────────────────────
# Answer is rejected for scoring if it fails these minimums.
# These are enforced in the future job-queue layer (Phase 5/6).
QUALITY_GATE = {
    "min_audio_duration_seconds": 15,   # < 15s = too short to analyse
    "min_face_presence_pct":      70.0, # face must be visible 70%+ of frames
    "min_word_count":             20,   # transcription too sparse
}

# ── Answer time limits (for UI — not enforced in scoring engine) ───────────────
ANSWER_TIME_LIMITS = {
    "behavioral_seconds":  120,  # 2 minutes
    "technical_seconds":   180,  # 3 minutes
}