"""
config/settings.py
──────────────────
Single source of truth for ALL project-wide constants.

Rules:
    - Never hardcode paths, thresholds, or model names inside pipeline files.
    - Every tunable value lives here. Change once → affects entire system.
    - Add a comment explaining the WHY for every non-obvious value.
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# BASE PATHS
# ─────────────────────────────────────────────────────────────────────────────

# __file__ = config/settings.py
# dirname(__file__) = config/
# dirname(dirname(__file__)) = project root (ai_interview_analyzer/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# All pipeline outputs go here — never write to project root
OUTPUT_DIR       = os.path.join(BASE_DIR, "output")
AUDIO_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "audio")
NLP_OUTPUT_DIR   = os.path.join(OUTPUT_DIR, "nlp")
VIDEO_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "video")
FINAL_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "final")
LOGS_DIR         = os.path.join(BASE_DIR, "logs")

# Default asset path for CLI / testing
DEFAULT_ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 1 (Extraction)
# ─────────────────────────────────────────────────────────────────────────────

# Whisper's internal processing runs at exactly 16,000 Hz.
# Extracting at this rate means no resampling overhead during transcription.
AUDIO_SAMPLE_RATE = 16000  # Hz

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 2 (Whisper Transcription)
# ─────────────────────────────────────────────────────────────────────────────

# Model selection rationale (do not change without hardware justification):
#   tiny   → 39M params,  ~74% accuracy   — too weak for technical speech
#   base   → 74M params,  ~83% accuracy   — acceptable for prototyping only
#   small  → 244M params, ~88-89% accuracy — best for 4GB VRAM GPU ← OUR CHOICE
#   medium → 769M params, ~92% accuracy   — risks CUDA OOM on long videos
#   large  → 1.5B params, ~95% accuracy   — requires 10+ GB VRAM, not viable
WHISPER_MODEL_SIZE = "small"

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 3 (WPM + Pause Detection)
# ─────────────────────────────────────────────────────────────────────────────

# Pause classification tiers (seconds)
# Values chosen from speech-language pathology literature:
#   < 0.3s  → not a meaningful pause (word boundary artifact, not hesitation)
#   0.3–1.0 → short: natural breathing, comma-level pause — acceptable
#   1.0–2.0 → medium: sentence-boundary or thinking pause — note if frequent
#   > 2.0   → long: clear hesitation / loss of thought — always flag to user
PAUSE_THRESHOLDS = {
    "short":  (0.3, 1.0),
    "medium": (1.0, 2.0),
    "long":   (2.0, float("inf"))
}

# WPM reference ranges for interview speech assessment
# Source: Toastmasters International + speech therapy benchmarks
#   < 90 WPM   → too slow — listener disengages
#   90–119     → slightly slow — acceptable, especially for technical content
#   120–160    → ideal interview pace — clear and confident
#   > 160      → too fast — hard to follow, signals nervousness
WPM_TOO_SLOW   = 90
WPM_IDEAL_LOW  = 120
WPM_IDEAL_HIGH = 160
WPM_TOO_FAST   = 180

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 4 (Lexical Filler Detection)
# ─────────────────────────────────────────────────────────────────────────────

# IMPORTANT — Why "so", "right", "okay", "well" are NOT included:
#
#   These words appear constantly in legitimate technical explanations:
#       "So the way recursion works is..."     → "so" = discourse connector
#       "Right, but the edge case here is..."  → "right" = acknowledgment
#       "Okay so let me explain..."            → "okay" = transition marker
#
#   Without sentence-context analysis, detecting these as fillers produces
#   false positives that wrongly penalize candidates for normal speech.
#   They will be added back once NLP pipeline provides context-aware tagging.
#   (Tracked: Phase 2 enhancement — context-sensitive filler detection)

FILLER_WORDS = [
    # Core hesitation sounds (high confidence — almost always fillers)
    "um", "uh", "uhh", "umm",
    # Verbal tics (context-dependent but high-frequency as fillers)
    "like",
    "you know",
    "you know what i mean",
    "basically",
    "literally",
    "actually",
    "kind of",
    "sort of",
    "i mean",
    # Vocal sounds Whisper transcribes when it catches them
    "hmm",
    "er",
    "ah"
]

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 5 (Non-Lexical Filler Detection)
# ─────────────────────────────────────────────────────────────────────────────

# These thresholds were calibrated on clean studio recordings.
# In noisy environments, energy_threshold may need raising to 0.005.
# Calibration guide:
#   If too many false positives (noise detected as filler) → raise energy_threshold
#   If real fillers are being missed → lower energy_threshold or zcr_threshold

# Minimum RMS energy to consider a pause window as "containing sound"
# Below this = pure silence
NONLEXICAL_ENERGY_THRESHOLD = 0.002

# Maximum Zero Crossing Rate to consider a sound as "voiced"
# Voiced sounds (vowels, hums) have LOW ZCR (smooth waveform)
# Noise and fricatives have HIGH ZCR (oscillates rapidly)
NONLEXICAL_ZCR_THRESHOLD    = 0.15

# Margin applied to each side of a pause window before analysis
# Prevents bleeding into adjacent word audio
NONLEXICAL_PAUSE_MARGIN_SEC = 0.05   # 50ms

# Minimum pause duration (after margin removal) to analyze
NONLEXICAL_MIN_PAUSE_SEC    = 0.15   # 150ms — shorter = likely boundary artifact

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 6 (Pitch Analysis)
# ─────────────────────────────────────────────────────────────────────────────

# pyin frequency search range
# C2 (~65 Hz)  = floor of male bass voice
# C7 (~2093 Hz) = ceiling well above any natural speech — safe upper bound
PITCH_FMIN_NOTE   = "C2"
PITCH_FMAX_NOTE   = "C7"

# Analysis window for pyin (samples at 16kHz)
# 2048 samples = 128ms window — good balance of time and frequency resolution
PITCH_FRAME_LENGTH = 2048

# Pitch variation score thresholds (coefficient of variation = std/mean × 100)
# < 10%  → monotone delivery — robotic, disengaging
# 10–20% → moderate variation — acceptable
# > 20%  → expressive delivery — engaging, confident
PITCH_VARIATION_MONOTONE  = 10.0
PITCH_VARIATION_MODERATE  = 20.0

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — SCORING ENGINE WEIGHTS (placeholder — finalized in Phase 4)
# ─────────────────────────────────────────────────────────────────────────────

# These are preliminary weights. Do NOT use until scoring_engine.py is built.
# Listed here so the rationale is documented early.
SCORING_WEIGHTS = {
    "audio": 0.30,   # WPM, pauses, fillers, pitch
    "nlp":   0.35,   # grammar, vocabulary, coherence, AI feedback
    "video": 0.35,   # presence, head pose, gaze, blink, expression
}
