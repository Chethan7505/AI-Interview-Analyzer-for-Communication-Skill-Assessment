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
# dirname(dirname(__file__)) = project root
# This resolves correctly regardless of where the project folder is located.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# All pipeline outputs go here — never write to project root
OUTPUT_DIR       = os.path.join(BASE_DIR, "output")
AUDIO_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "audio")
NLP_OUTPUT_DIR   = os.path.join(OUTPUT_DIR, "nlp")
VIDEO_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "video")
FINAL_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "final")
LOGS_DIR         = os.path.join(BASE_DIR, "logs")

DEFAULT_ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 1 (Extraction)
# ─────────────────────────────────────────────────────────────────────────────

AUDIO_SAMPLE_RATE = 16000  # Hz — Whisper's native rate, no resampling needed

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 2 (Whisper Transcription)
# ─────────────────────────────────────────────────────────────────────────────

# Model selection rationale:
#   tiny   → 39M params,  ~74% accuracy   — too weak
#   base   → 74M params,  ~83% accuracy   — prototyping only
#   small  → 244M params, ~88-89% accuracy — best for 4GB VRAM ← OUR CHOICE
#   medium → 769M params, ~92% accuracy   — risks CUDA OOM
#   large  → 1.5B params, ~95% accuracy   — needs 10+ GB VRAM
WHISPER_MODEL_SIZE = "small"

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 3 (WPM + Pause Detection)
# ─────────────────────────────────────────────────────────────────────────────

# Pause tiers from speech-language pathology literature:
#   < 0.3s  → word boundary artifact, ignore
#   0.3–1.0 → short: natural breath/comma pause
#   1.0–2.0 → medium: sentence boundary or thinking pause
#   > 2.0   → long: hesitation — always flag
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
# AUDIO PIPELINE — MODULE 4 (Lexical Filler Detection — SCORING)
# ─────────────────────────────────────────────────────────────────────────────

# These are used in Phase 1 for COUNTING fillers and penalizing score.
# "so", "right", "okay", "well" excluded — high false positive rate in
# technical explanations (e.g. "So the way recursion works is...")
FILLER_WORDS = [
    "um", "uh", "uhh", "umm",
    "like",
    "you know", "you know what i mean",
    "basically", "literally", "actually",
    "kind of", "sort of", "i mean",
    "hmm", "er", "ah"
]

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 5 (Non-Lexical Filler Detection)
# ─────────────────────────────────────────────────────────────────────────────

NONLEXICAL_ENERGY_THRESHOLD = 0.002
NONLEXICAL_ZCR_THRESHOLD    = 0.15
NONLEXICAL_PAUSE_MARGIN_SEC = 0.05
NONLEXICAL_MIN_PAUSE_SEC    = 0.15

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PIPELINE — MODULE 6 (Pitch Analysis)
# ─────────────────────────────────────────────────────────────────────────────

PITCH_FMIN_NOTE    = "C2"
PITCH_FMAX_NOTE    = "C7"
PITCH_FRAME_LENGTH = 2048

PITCH_VARIATION_MONOTONE = 10.0   # % — below this = monotone
PITCH_VARIATION_MODERATE = 20.0   # % — above this = expressive

# ─────────────────────────────────────────────────────────────────────────────
# NLP PIPELINE — MODULE 1 (Transcript Cleaner — CLEANING only)
# ─────────────────────────────────────────────────────────────────────────────

# CRITICAL DISTINCTION vs FILLER_WORDS above:
#
#   FILLER_WORDS (Phase 1):
#       PURPOSE — SCORING/COUNTING. We count how many times candidate said these.
#       SCOPE — broader list including "like", "basically" (context-dependent)
#
#   NLP_FILLER_PATTERNS (Phase 2):
#       PURPOSE — CLEANING. We REMOVE these from text before grammar/NLP analysis.
#       SCOPE — ONLY sounds with zero semantic value, safe to delete anywhere.
#
#   Why we do NOT remove "like", "basically", "so", "right", "okay" here:
#       "I was like, completely wrong about that."   → "like" = part of sentence
#       "Basically, recursion calls itself."         → discourse marker, not noise
#       Removing mid-sentence words breaks syntactic structure.
#       LanguageTool then flags OUR removals as errors — corrupting grammar score.

NLP_FILLER_PATTERNS = [
    r'\bum+\b',    # um, umm, ummm  → pure hesitation sound
    r'\buh+\b',    # uh, uhh        → pure hesitation sound
    r'\bhmm+\b',   # hm, hmm, hmmm  → voiced thinking sound
    r'\beh\b',     # eh             → filler interjection
    r'\ber\b',     # er             → British/Indian hesitation marker
]

# ─────────────────────────────────────────────────────────────────────────────
# NLP PIPELINE — MODULE 2 (Grammar Analysis)
# ─────────────────────────────────────────────────────────────────────────────

# Technical terms LanguageTool incorrectly flags as errors.
# Add domain-specific terms as the project grows.
TECH_WHITELIST = {
    "whisper", "mediapipe", "opencv", "spacy", "groq", "llama",
    "ffmpeg", "bca", "pca", "streamlit", "fastapi", "jupyter",
    "numpy", "librosa", "pytorch", "tensorflow", "anaconda",
    "api", "nlp", "ml", "ai", "mit", "fgc", "json", "wav",
    "github", "conda", "pip", "venv", "lstm", "bert", "gpt",
    "cuda", "gpu", "cpu", "ram", "sql", "nosql", "http", "url"
}

# Normalizes LanguageTool's inconsistent category strings into stable buckets.
GRAMMAR_CATEGORY_MAP = {
    "grammar"        : "GRAMMAR",
    "possible typo"  : "SPELLING",
    "typos"          : "SPELLING",
    "spelling"       : "SPELLING",
    "typography"     : "TYPOGRAPHY",
    "punctuation"    : "TYPOGRAPHY",
    "style"          : "STYLE",
    "plain english"  : "STYLE",
    "redundancy"     : "STYLE",
    "collocations"   : "GRAMMAR",
    "confused words" : "GRAMMAR",
}

GRAMMAR_KNOWN_CATEGORIES = {"GRAMMAR", "TYPOGRAPHY", "STYLE", "SPELLING", "OTHER"}

# Grammar score = 100 - (error_density_per_100_words × PENALTY)
# 3 errors/100w → 100 - (3 × 8) = 76  "Acceptable"
# 6 errors/100w → 100 - (6 × 8) = 52  "Needs work"
# Calibrated to align with human assessor benchmarks at 2–8 errors/100w range.
GRAMMAR_PENALTY_PER_ERROR_DENSITY = 8.0

# ─────────────────────────────────────────────────────────────────────────────
# NLP PIPELINE — MODULE 3 (Vocabulary Scoring)
# ─────────────────────────────────────────────────────────────────────────────

# Root TTR = unique_content_words / sqrt(total_content_words)
#   < 4    → low diversity — repetitive speech
#   4–6    → medium — acceptable for technical content
#   > 6    → high — strong vocabulary range
VOCAB_ROOT_TTR_LOW    = 4.0
VOCAB_ROOT_TTR_MEDIUM = 6.0

# Lexical density = content_words / all_words
#   < 0.40       → too many function/filler words
#   0.40–0.65    → good range for interview speech
#   > 0.65       → overly dense, may sound robotic
VOCAB_LEX_DENSITY_LOW  = 0.40
VOCAB_LEX_DENSITY_HIGH = 0.65

# Root TTR of 10 = exceptional. Used to normalize bar chart to 0–1 range.
VOCAB_ROOT_TTR_DISPLAY_MAX = 10.0

# ─────────────────────────────────────────────────────────────────────────────
# NLP PIPELINE — MODULE 4 (Semantic Coherence)
# ─────────────────────────────────────────────────────────────────────────────

# Cosine similarity below this = topic drift between adjacent sentences.
# Calibrated for en_core_web_sm averaged vectors.
COHERENCE_DRIFT_THRESHOLD     = 0.30

# Minimum word count for a sentence to be included in coherence analysis.
# Shorter sentences = insufficient semantic content for valid vector comparison.
COHERENCE_MIN_SENTENCE_WORDS  = 5

# ─────────────────────────────────────────────────────────────────────────────
# NLP PIPELINE — MODULE 5 (AI Feedback via Groq)
# ─────────────────────────────────────────────────────────────────────────────

# Always check https://console.groq.com/docs/models for latest available model.
# llama3-70b-8192 was decommissioned — do NOT revert to it.
GROQ_MODEL       = "llama-3.3-70b-versatile"
GROQ_MAX_TOKENS  = 1000
GROQ_TEMPERATURE = 0.3   # Low = consistent, professional tone

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — SCORING ENGINE WEIGHTS (placeholder — finalized in Phase 4)
# ─────────────────────────────────────────────────────────────────────────────

SCORING_WEIGHTS = {
    "audio": 0.30,
    "nlp":   0.35,
    "video": 0.35,
}