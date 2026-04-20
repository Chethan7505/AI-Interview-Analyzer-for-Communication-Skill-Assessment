
"""
src/nlp_pipeline.py
───────────────────
Phase 2: NLP Analysis Pipeline

Architecture: Class-based (NLPPipeline)
    Consistent with AudioPipeline. Single run() entry point.
    Each module is a method — testable in isolation.

Modules (in execution order):
    1. load_audio_results        → Load Phase 1 JSON output
    2. clean_transcript          → Remove pure hesitation sounds for NLP use
    3. repair_artifacts          → Fix Whisper transcription artifacts
    4. analyze_grammar           → LanguageTool local Java server
    5. score_vocabulary          → spaCy Root TTR + Lexical Density
    6. analyze_coherence         → spaCy sentence vectors + drift detection
    7. generate_ai_feedback      → Groq API → structured JSON feedback
    8. generate_dashboard        → 6-panel matplotlib chart
    9. save_results              → nlp_results.json

Entry point (CLI):
    python src/nlp_pipeline.py --audio output/audio/audio_results.json

Entry point (from other modules):
    from src.nlp_pipeline import NLPPipeline
    pipeline = NLPPipeline(audio_results_path="...", output_dir="output/nlp")
    results  = pipeline.run()

API Key:
    Loaded from .env file (never hardcoded).
    Create .env from .env.template and set GROQ_API_KEY=your_key_here
"""

import json
import logging
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("language_tool_python").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — no GUI popup in server mode
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import spacy
import language_tool_python
from groq import Groq

# ── Internal imports ──────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.settings import (
    NLP_FILLER_PATTERNS,
    TECH_WHITELIST,
    GRAMMAR_CATEGORY_MAP,
    GRAMMAR_KNOWN_CATEGORIES,
    GRAMMAR_PENALTY_PER_ERROR_DENSITY,
    VOCAB_ROOT_TTR_LOW,
    VOCAB_ROOT_TTR_MEDIUM,
    VOCAB_LEX_DENSITY_LOW,
    VOCAB_LEX_DENSITY_HIGH,
    VOCAB_ROOT_TTR_DISPLAY_MAX,
    COHERENCE_DRIFT_THRESHOLD,
    COHERENCE_MIN_SENTENCE_WORDS,
    GROQ_MODEL,
    GROQ_MAX_TOKENS,
    GROQ_TEMPERATURE,
    LOGS_DIR,
)
from src.utils.logger import get_logger
from src.utils.file_utils import ensure_dir, save_json, load_json


def _load_groq_api_key() -> str:
    """
    Load Groq API key from environment.

    Priority order:
        1. GROQ_API_KEY already set in system environment (e.g. CI/CD, Render)
        2. .env file in project root (local development)

    Why not hardcode the key? 
        A hardcoded key in source code will be committed to GitHub.
        GitHub scans for exposed secrets and so do attackers.
        Groq will automatically revoke publicly exposed keys.

    Raises:
        EnvironmentError : If key is not found in either location.
    """
    # Check if already set in environment (production / CI)
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key

    # Try loading from .env file (local development)
    env_path = os.path.join(_PROJECT_ROOT, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GROQ_API_KEY=") and not line.startswith("#"):
                    value = line.split("=", 1)[1].strip()
                    if value and value != "your_groq_api_key_here":
                        return value

    raise EnvironmentError(
        "GROQ_API_KEY not found.\n"
        "Steps to fix:\n"
        "  1. Copy .env.template to .env\n"
        "  2. Open .env and set: GROQ_API_KEY=your_actual_key_here\n"
        "  3. Get a key at: https://console.groq.com\n"
        "  4. Never commit .env to GitHub"
    )


class NLPPipeline:
    """
    End-to-end NLP analysis for interview communication assessment.

    Takes Phase 1 audio_results.json as input.
    Outputs nlp_results.json + nlp_dashboard.png.

    Attributes (populated after run()):
        _audio_data       : Loaded Phase 1 JSON dict
        _raw_transcript   : Original transcript from Phase 1
        _clean_text       : Transcript after filler removal (for vocab/coherence)
        _grammar_input    : clean_text after artifact repair (for grammar)
        _grammar_results  : Grammar analysis results dict
        _vocab_results    : Vocabulary scoring results dict
        _coherence_results: Semantic coherence results dict
        _ai_feedback      : Groq API feedback dict
    """

    def __init__(self, audio_results_path: str, output_dir: str):
        """
        Parameters:
            audio_results_path : Path to audio_results.json from Phase 1.
            output_dir         : Directory to save NLP outputs.
        """
        self.audio_results_path = audio_results_path
        self.output_dir         = ensure_dir(output_dir)
        self.results_path       = os.path.join(output_dir, "nlp_results.json")
        self.chart_path         = os.path.join(output_dir, "nlp_dashboard.png")

        self.logger = get_logger("NLPPipeline", log_dir=LOGS_DIR)

        # Internal state
        self._audio_data        = None
        self._raw_transcript    = None
        self._clean_text        = None
        self._grammar_input     = None
        self._fillers_removed   = 0
        self._repair_log        = []
        self._grammar_results   = None
        self._vocab_results     = None
        self._coherence_results = None
        self._ai_feedback       = None

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 1: Load Phase 1 Results
    # ──────────────────────────────────────────────────────────────────────────

    def load_audio_results(self) -> dict:
        """
        Load Phase 1 audio_results.json.

        Why not accept raw transcript as input?
            The NLP pipeline needs multiple Phase 1 values:
            WPM, filler counts, pitch — all go into the AI feedback payload.
            Loading the full JSON is cleaner than passing 6 separate arguments.

        Returns:
            Phase 1 results dict.

        Raises:
            FileNotFoundError : If audio_results.json does not exist.
        """
        self.logger.info(f"Loading Phase 1 results: {self.audio_results_path}")
        self._audio_data     = load_json(self.audio_results_path)
        self._raw_transcript = self._audio_data["transcript"]

        word_count = len(self._raw_transcript.split())
        self.logger.info(
            f"Transcript loaded — {word_count} words | "
            f"Gross WPM: {self._audio_data['wpm_pause']['gross_wpm']} | "
            f"Fillers: {self._audio_data['fillers']['filler_ratio_%']}%"
        )
        return self._audio_data

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 2: Transcript Cleaner
    # ──────────────────────────────────────────────────────────────────────────

    def clean_transcript(self) -> str:
        """
        Remove pure hesitation sounds from transcript for NLP analysis.

        WHAT we remove:
            Only sounds with ZERO semantic value that are safe to delete
            from any position in a sentence: um, uh, hmm, eh, er.

        WHAT we do NOT remove:
            "like", "basically", "actually", "so", "right", "okay"
            These are discourse markers that may be mid-sentence.
            Removing them breaks sentence structure → LanguageTool then
            flags our removals as grammar errors → corrupted score.
            They were already counted and penalized in Phase 1.

        Self-correction detection:
            Pattern: "word — i mean/sorry/actually replacement"
            We keep the correction, discard the original slip.
            Example: "I was — I mean I am ready" → "I am ready"

        Returns:
            Cleaned transcript string.

        Raises:
            RuntimeError : If load_audio_results() has not been called.
        """
        if self._audio_data is None:
            raise RuntimeError("load_audio_results() must be called first.")

        cleaned = self._raw_transcript

        # ── Self-correction removal ───────────────────────────────────────────
        # Captures "word — i mean/sorry/actually replacement"
        # Keeps the correction, discards the original error
        cleaned = re.sub(
            r'\b\w+\s*[-–—]\s*(?:i mean|i meant|sorry|actually|no wait)\s+',
            '',
            cleaned
        )

        # ── Filler removal (high-confidence only) ────────────────────────────
        removed_count = 0
        for pattern in NLP_FILLER_PATTERNS:
            found = re.findall(pattern, cleaned, flags=re.IGNORECASE)
            removed_count += len(found)
            cleaned = re.sub(pattern, ' ', cleaned, flags=re.IGNORECASE)

        # ── Normalize whitespace and stray punctuation ────────────────────────
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        cleaned = re.sub(r'\s([?.!,;:])', r'\1', cleaned)        # "word ." → "word."
        cleaned = re.sub(r'([?.!])\s*([?.!])+', r'\1', cleaned)  # "word.." → "word."

        self._clean_text      = cleaned
        self._fillers_removed = removed_count

        self.logger.info(
            f"Transcript cleaned — "
            f"{removed_count} hesitation sounds removed | "
            f"{len(cleaned.split())} words remain"
        )
        return self._clean_text

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 3: Whisper Artifact Repair
    # ──────────────────────────────────────────────────────────────────────────

    def repair_artifacts(self) -> str:
        """
        Detect and remove Whisper-specific transcription artifacts.

        Why this step exists:
            Whisper sometimes produces artifacts that are NOT candidate errors.
            Feeding them to LanguageTool inflates the grammar error count,
            penalizing the candidate for Whisper's failures, not their own.

        Artifacts we fix:
            1. Repeated phrases — "I worked on I worked on" → "I worked on"
               Pattern: phrase of 15–80 chars repeated back-to-back.
            2. Orphaned fragments — "Processing MP4." / "Extracting audio."
               Pattern: sentence < 4 words starting with a gerund (verb+ing).
               These are Whisper mishearing its own log messages.

        We LOG every removal for transparency — we are not hiding errors.
        We are separating Whisper's noise from the candidate's actual language.

        Returns:
            Artifact-repaired text ready for grammar analysis.

        Raises:
            RuntimeError : If clean_transcript() has not been called.
        """
        if self._clean_text is None:
            raise RuntimeError("clean_transcript() must be called first.")

        repaired   = self._clean_text
        repair_log = []

        # ── Fix 1: Repeated phrase removal ───────────────────────────────────
        repeat_pattern = re.compile(
            r'\b(.{15,80}?)\s+\1\b',
            re.IGNORECASE
        )
        for match in repeat_pattern.finditer(repaired):
            repair_log.append({
                "type"   : "repeated_phrase",
                "removed": match.group(0)[:80],
                "kept"   : match.group(1)[:40]
            })
        repaired = repeat_pattern.sub(r'\1', repaired)

        # ── Fix 2: Orphaned fragment removal ─────────────────────────────────
        sentences_raw  = re.split(r'(?<=[.!?])\s+', repaired)
        filtered_sents = []
        for sent in sentences_raw:
            words = sent.strip().split()
            if len(words) < 4 and words:
                # Gerund-start short fragment = classic Whisper artifact
                if re.match(r'\b\w+ing\b', words[0], re.IGNORECASE):
                    repair_log.append({
                        "type"   : "orphaned_fragment",
                        "removed": sent.strip()[:70],
                        "reason" : "Short gerund-start — likely Whisper artifact"
                    })
                    continue
            filtered_sents.append(sent)
        repaired = ' '.join(filtered_sents)

        # ── Normalize ────────────────────────────────────────────────────────
        repaired = re.sub(r'\s+', ' ', repaired).strip()
        repaired = re.sub(r'\s([?.!,;:])', r'\1', repaired)

        self._grammar_input = repaired
        self._repair_log    = repair_log

        if repair_log:
            self.logger.info(f"Artifact repair — {len(repair_log)} artifacts removed:")
            for item in repair_log:
                self.logger.info(f"  [{item['type']}] → \"{item['removed']}\"")
        else:
            self.logger.info("Artifact repair — no artifacts detected")

        return self._grammar_input

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 4: Grammar Analysis (LanguageTool)
    # ──────────────────────────────────────────────────────────────────────────

    def analyze_grammar(self) -> dict:
        """
        Analyze grammar using LanguageTool local Java server.

        How LanguageTool works:
            language_tool_python auto-starts a Java server on first call.
            You never interact with Java directly.
            Text goes in → Match objects come back.
            Each Match: rule ID, message, category, context, replacement suggestions.

        Why we filter with TECH_WHITELIST:
            LanguageTool flags "spaCy", "Whisper", "MediaPipe" as misspellings.
            These are not errors — they are domain-specific terms.
            We extract the actual error token from context and check against
            our whitelist before counting.

        Grammar score formula:
            100 - (errors_per_100_words × GRAMMAR_PENALTY_PER_ERROR_DENSITY)
            Clamped to [0, 100].

        lt_tool.close() in finally:
            Critical — terminates the Java server process.
            Without finally, an exception mid-analysis leaves Java running
            indefinitely in the background, consuming ~200MB RAM.

        ⚠️ First call: ~15 seconds Java startup. Normal behavior.

        Returns:
            Grammar results dict with score, error counts, categorized details.

        Raises:
            RuntimeError : If repair_artifacts() has not been called.
        """
        if self._grammar_input is None:
            raise RuntimeError("repair_artifacts() must be called first.")

        self.logger.info("Initializing LanguageTool (first call: ~15 sec Java startup)...")
        lt_tool = language_tool_python.LanguageTool('en-US')

        try:
            raw_matches = lt_tool.check(self._grammar_input)
            self.logger.info(f"Raw matches: {len(raw_matches)}")

            # ── Filter whitelist false positives ──────────────────────────────
            def _is_false_positive(match) -> bool:
                try:
                    start = match.offsetInContext
                    end   = start + match.errorLength
                    token = match.context[start:end].lower().strip()
                    return token in TECH_WHITELIST
                except Exception:
                    return False

            filtered_matches = [m for m in raw_matches if not _is_false_positive(m)]
            self.logger.info(f"After whitelist filter: {len(filtered_matches)} real errors")

            # ── Categorize by error type ──────────────────────────────────────
            error_buckets = {cat: [] for cat in GRAMMAR_KNOWN_CATEGORIES}

            for match in filtered_matches:
                raw_cat    = (match.category or "other").lower().strip()
                normalized = GRAMMAR_CATEGORY_MAP.get(raw_cat, "OTHER").upper()
                target     = normalized if normalized in GRAMMAR_KNOWN_CATEGORIES else "OTHER"
                error_buckets[target].append({
                    "rule_id"     : match.rule_id,
                    "message"     : match.message,
                    "suggestions" : match.replacements[:3] if match.replacements else [],
                    "context"     : match.context[:100],
                    "raw_category": match.category
                })

            # ── Compute score ─────────────────────────────────────────────────
            total_words_clean = len(self._clean_text.split())
            total_errors      = len(filtered_matches)
            error_density     = (
                round((total_errors / total_words_clean) * 100, 2)
                if total_words_clean > 0 else 0.0
            )
            grammar_score = round(
                max(0.0, 100.0 - (error_density * GRAMMAR_PENALTY_PER_ERROR_DENSITY)),
                1
            )

            self._grammar_results = {
                "total_errors"                : total_errors,
                "error_density_per_100_words" : error_density,
                "grammar_score"               : grammar_score,
                "error_breakdown"             : {
                    cat: len(errs) for cat, errs in error_buckets.items()
                },
                "error_details"               : error_buckets
            }

            self.logger.info(
                f"Grammar — errors: {total_errors} | "
                f"density: {error_density}/100w | "
                f"score: {grammar_score}/100"
            )

        finally:
            lt_tool.close()   # Always terminate Java process, even on exception

        return self._grammar_results

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 5: Vocabulary Scoring
    # ──────────────────────────────────────────────────────────────────────────

    def score_vocabulary(self) -> dict:
        """
        Measure vocabulary diversity and richness using spaCy.

        Metrics:

        Raw TTR (Type-Token Ratio):
            = unique_words / total_words
            Problem: longer transcripts always have lower TTR (you repeat words
            more in longer speech). Comparing a 100-word answer to a 500-word
            answer with raw TTR is meaningless.

        Root TTR (corrected):
            = unique_words / sqrt(total_words)
            Corrects for length bias. Standard in computational linguistics.
            We use this — not raw TTR — for actual quality assessment.

        Lexical Density:
            = content_words / all_words
            Content words = nouns, verbs, adjectives, adverbs (meaningful words)
            Function words = the, is, of, and (structure, no meaning)
            Higher density = more substantive, information-dense speech.

        Why we exclude stopwords from TTR:
            "the cat sat on the mat" → raw TTR = 5/6 = 0.83 (misleadingly high)
            Content words only: "cat sat mat" → TTR = 1.0 (correct picture)
            Stopwords inflate uniqueness metrics without reflecting vocabulary.

        Returns:
            Vocabulary results dict.

        Raises:
            RuntimeError : If clean_transcript() has not been called.
        """
        if self._clean_text is None:
            raise RuntimeError("clean_transcript() must be called first.")

        self.logger.info("Loading spaCy model and analyzing vocabulary...")
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(self._clean_text)

        # Content tokens: exclude stopwords, punctuation, spaces, single chars
        content_tokens = [
            token for token in doc
            if not token.is_stop
            and not token.is_punct
            and not token.is_space
            and token.is_alpha
            and len(token.text) > 1
        ]

        all_words    = [t.text.lower() for t in content_tokens]
        unique_words = set(all_words)

        total_content = len(all_words)
        total_unique  = len(unique_words)

        if total_content == 0:
            self.logger.warning("No content words found — transcript may be too short.")
            self._vocab_results = {
                "total_content_words": 0, "unique_content_words": 0,
                "raw_ttr": 0, "root_ttr": 0, "lexical_density": 0,
                "avg_word_length": 0, "top_repeated_words": [],
                "interpretation": {"root_ttr_band": "low", "lex_dens_band": "low"}
            }
            return self._vocab_results

        raw_ttr  = round(total_unique / total_content, 4)
        root_ttr = round(total_unique / (total_content ** 0.5), 4)

        # Lexical density: content / all non-punctuation tokens
        all_non_punct = [t for t in doc if not t.is_punct and not t.is_space]
        lex_density   = round(
            len(content_tokens) / len(all_non_punct), 4
        ) if all_non_punct else 0

        avg_word_len = round(
            sum(len(w) for w in all_words) / total_content, 2
        )

        # Top repeated content words (frequency > 1, sorted descending)
        word_freq = {}
        for w in all_words:
            word_freq[w] = word_freq.get(w, 0) + 1

        top_repeated = sorted(
            [(w, c) for w, c in word_freq.items() if c > 1],
            key=lambda x: x[1], reverse=True
        )[:10]

        self._vocab_results = {
            "total_content_words" : total_content,
            "unique_content_words": total_unique,
            "raw_ttr"             : raw_ttr,
            "root_ttr"            : root_ttr,
            "lexical_density"     : lex_density,
            "avg_word_length"     : avg_word_len,
            "top_repeated_words"  : top_repeated,
            "interpretation": {
                "root_ttr_band"  : (
                    "high"   if root_ttr > VOCAB_ROOT_TTR_MEDIUM else
                    "medium" if root_ttr > VOCAB_ROOT_TTR_LOW    else
                    "low"
                ),
                "lex_dens_band"  : (
                    "good" if VOCAB_LEX_DENSITY_LOW <= lex_density <= VOCAB_LEX_DENSITY_HIGH else
                    "low"  if lex_density < VOCAB_LEX_DENSITY_LOW else
                    "high"
                )
            }
        }

        self.logger.info(
            f"Vocabulary — Root TTR: {root_ttr} | "
            f"Lex density: {lex_density} | "
            f"Avg word len: {avg_word_len}"
        )
        return self._vocab_results

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 6: Semantic Coherence
    # ──────────────────────────────────────────────────────────────────────────

    def analyze_coherence(self) -> dict:
        """
        Measure how smoothly the candidate transitions between ideas.

        Method: Adjacent sentence cosine similarity via spaCy word vectors.

        Cosine similarity:
            Every sentence → averaged word vector (96 dimensions in sm model).
            sim(A, B) = 1.0 → sentences talk about the same thing
            sim(A, B) = 0.0 → completely unrelated topics
            sim(A, B) < DRIFT_THRESHOLD → topic jump flagged

        Why adjacent pairs only (not all pairs)?
            We measure flow between consecutive sentences.
            Comparing sentence 1 to sentence 15 is meaningless for fluency.
            Adjacent comparison = "does this sentence connect to the previous one?"

        Honest limitation (documented in output):
            en_core_web_sm uses averaged word vectors (96 dim).
            These are coarser than transformer-based sentence embeddings.
            They give reliable RELATIVE comparisons but not clinical accuracy.
            For production → replace with sentence-transformers/all-MiniLM-L6-v2.

        voiced_f0 check (vec.vector_norm > 0):
            Prevents silent ZeroDivisionError when spaCy can't vectorize a sentence
            (e.g., sentence contains only OOV words or numbers).

        Returns:
            Coherence results dict with drift points and per-pair scores.

        Raises:
            RuntimeError : If clean_transcript() has not been called.
        """
        if self._clean_text is None:
            raise RuntimeError("clean_transcript() must be called first.")

        self.logger.info("Analyzing semantic coherence...")
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(self._clean_text)

        # Filter short sentences — not enough content for vector comparison
        sentences = [
            sent.text.strip()
            for sent in doc.sents
            if len(sent.text.strip().split()) >= COHERENCE_MIN_SENTENCE_WORDS
        ]

        self.logger.info(
            f"Sentences ≥ {COHERENCE_MIN_SENTENCE_WORDS} words: {len(sentences)}"
        )

        coherence_scores = []
        drift_points     = []

        if len(sentences) >= 2:
            for i in range(len(sentences) - 1):
                vec_a = nlp(sentences[i])
                vec_b = nlp(sentences[i + 1])

                if vec_a.vector_norm > 0 and vec_b.vector_norm > 0:
                    sim = round(float(vec_a.similarity(vec_b)), 4)
                    coherence_scores.append(sim)

                    if sim < COHERENCE_DRIFT_THRESHOLD:
                        drift_points.append({
                            "at_sentence_index": i + 1,
                            "similarity_score"  : sim,
                            "from_sentence"     : sentences[i][:70] + "...",
                            "to_sentence"       : sentences[i + 1][:70] + "..."
                        })
                else:
                    # Can't vectorize — append None to keep index alignment
                    coherence_scores.append(None)

            valid_scores = [s for s in coherence_scores if s is not None]
            mean_coh = round(float(np.mean(valid_scores)), 3) if valid_scores else 0.0
            min_coh  = round(float(np.min(valid_scores)),  3) if valid_scores else 0.0
            std_coh  = round(float(np.std(valid_scores)),  3) if valid_scores else 0.0
        else:
            valid_scores = []
            mean_coh = min_coh = std_coh = 0.0
            self.logger.warning(
                "Too few sentences for coherence analysis. "
                "Need at least 2 sentences with ≥5 words each."
            )

        self._coherence_results = {
            "num_sentences"     : len(sentences),
            "mean_coherence"    : mean_coh,
            "min_coherence"     : min_coh,
            "std_coherence"     : std_coh,
            "coherence_score_100": round(mean_coh * 100, 1),
            "num_drift_points"  : len(drift_points),
            "drift_points"      : drift_points,
            "per_pair_scores"   : coherence_scores,
            "disclaimer"        : (
                "Scores computed with en_core_web_sm averaged word vectors. "
                "Use for relative comparison only, not absolute thresholds."
            )
        }

        self.logger.info(
            f"Coherence — mean: {mean_coh} | "
            f"drift points: {len(drift_points)} | "
            f"score: {round(mean_coh * 100, 1)}/100"
        )
        return self._coherence_results

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 7: AI Feedback Generation (Groq)
    # ──────────────────────────────────────────────────────────────────────────

    def generate_ai_feedback(self) -> dict:
        """
        Generate structured feedback using Groq API → Llama 3.3 70B.

        Design principle (critical to understand):
            We do NOT send raw transcript and ask the AI to "analyze it."
            That produces vague, uncontrolled, inconsistent output.

            Instead: we send structured numeric metrics as JSON.
            The AI's ONLY job is converting numbers → natural language feedback.
            All actual analysis was done by our deterministic modules above.
            This separation means:
                - Our scores are reproducible (same input = same output)
                - AI feedback is grounded in real numbers, not hallucinated
                - Phase 4 (scoring engine) can parse the JSON reliably

        Temperature = 0.3:
            Low temperature = more deterministic, professional, consistent.
            High temperature = creative/random → not appropriate for coaching.

        API key security:
            Loaded via _load_groq_api_key() — reads from .env file.
            Never hardcoded in source. Never committed to GitHub.

        Error handling (two separate catches):
            json.JSONDecodeError → model returned malformed JSON despite instructions.
                Save raw response for debugging. Pipeline continues.
            Exception → API call failed (network, quota, auth).
                Log the error. Pipeline continues with empty feedback.

        Returns:
            Feedback dict with score, strengths, improvement areas.
            On error: dict with "error" key containing error message.

        Raises:
            RuntimeError : If upstream modules haven't all run.
        """
        for attr_name, attr_val in [
            ("_grammar_results",   self._grammar_results),
            ("_vocab_results",     self._vocab_results),
            ("_coherence_results", self._coherence_results),
            ("_audio_data",        self._audio_data),
        ]:
            if attr_val is None:
                raise RuntimeError(
                    f"generate_ai_feedback() requires {attr_name} to be set. "
                    "Call run() instead of calling methods directly."
                )

        # ── Load API key ──────────────────────────────────────────────────────
        try:
            api_key = _load_groq_api_key()
        except EnvironmentError as e:
            self.logger.error(str(e))
            self._ai_feedback = {"error": "api_key_not_configured", "detail": str(e)}
            return self._ai_feedback

        # ── Build metrics payload to send ─────────────────────────────────────
        # We send only the numbers needed for feedback.
        # We do NOT send the transcript — AI should not re-analyze text,
        # only convert our computed numbers into natural language.
        metrics_payload = {
            "audio_metrics": {
                "gross_wpm"              : self._audio_data["wpm_pause"]["gross_wpm"],
                "net_wpm"                : self._audio_data["wpm_pause"]["net_wpm"],
                "total_pauses"           : sum(
                    self._audio_data["wpm_pause"]["pause_counts"].values()
                ),
                "long_pauses_count"      : self._audio_data["wpm_pause"]["pause_counts"].get("long", 0),
                "filler_ratio_percent"   : self._audio_data["fillers"]["filler_ratio_%"],
                "filler_words_used"      : self._audio_data["fillers"]["filler_counts"],
                "pitch_variation_percent": self._audio_data["pitch"]["variation_score_%"],
                "pitch_mean_hz"          : self._audio_data["pitch"]["pitch_mean_hz"]
            },
            "nlp_metrics": {
                "grammar_errors"         : self._grammar_results["total_errors"],
                "error_density_per_100w" : self._grammar_results["error_density_per_100_words"],
                "grammar_score"          : self._grammar_results["grammar_score"],
                "error_types"            : self._grammar_results["error_breakdown"],
                "vocabulary_root_ttr"    : self._vocab_results["root_ttr"],
                "lexical_density"        : self._vocab_results["lexical_density"],
                "avg_word_length"        : self._vocab_results["avg_word_length"],
                "semantic_coherence"     : self._coherence_results["mean_coherence"],
                "topic_drift_points"     : self._coherence_results["num_drift_points"]
            }
        }

        SYSTEM_PROMPT = """You are an expert interview communication coach.
You will receive structured metrics from an AI analysis system.
Based ONLY on these metrics, generate honest, actionable feedback.

Rules:
- Do not invent problems not supported by the metrics
- Do not overclaim: you cannot assess content quality, only communication
- Be specific: reference actual numbers from the metrics
- Be constructive: every weakness must have a concrete improvement tip

Return ONLY a valid JSON object — no markdown fences, no preamble:
{
  "overall_summary": "2-3 honest sentences referencing actual metric values",
  "communication_score": <integer 0-100>,
  "strengths": [
    "specific strength with metric reference",
    "specific strength with metric reference"
  ],
  "improvement_areas": [
    {
      "area": "short label",
      "observation": "what the metric shows",
      "suggestion": "one concrete, actionable thing to practice"
    }
  ],
  "priority_action": "single most impactful thing to work on first"
}"""

        USER_PROMPT = (
            "Here are the communication analysis metrics for this interview candidate.\n"
            "Generate structured feedback based strictly on these numbers:\n\n"
            + json.dumps(metrics_payload, indent=2)
        )

        self.logger.info(f"Calling Groq API ({GROQ_MODEL})...")
        client     = Groq(api_key=api_key)
        raw_text   = ""

        try:
            response = client.chat.completions.create(
                model       = GROQ_MODEL,
                messages    = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": USER_PROMPT}
                ],
                temperature = GROQ_TEMPERATURE,
                max_tokens  = GROQ_MAX_TOKENS
            )

            raw_text = response.choices[0].message.content.strip()

            # Strip markdown fences if model added them despite instructions
            raw_text = re.sub(r'^```(?:json)?\s*', '', raw_text)
            raw_text = re.sub(r'\s*```$', '', raw_text).strip()

            self._ai_feedback = json.loads(raw_text)

            self.logger.info(
                f"AI Feedback — score: {self._ai_feedback.get('communication_score', 'N/A')}/100 | "
                f"strengths: {len(self._ai_feedback.get('strengths', []))} | "
                f"improvements: {len(self._ai_feedback.get('improvement_areas', []))}"
            )

        except json.JSONDecodeError as e:
            # Model returned non-JSON despite explicit instruction
            self.logger.warning(f"AI response was not valid JSON: {e}")
            self.logger.warning(f"Raw response (first 200 chars): {raw_text[:200]}")
            self._ai_feedback = {
                "error"        : "json_parse_failed",
                "raw_response" : raw_text
            }

        except Exception as e:
            # API call failed — network, authentication, quota
            self.logger.error(f"Groq API call failed: {e}")
            self._ai_feedback = {"error": str(e)}

        return self._ai_feedback

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 8: Dashboard Generation
    # ──────────────────────────────────────────────────────────────────────────

    def generate_dashboard(self) -> str:
        """
        Generate and save a 6-panel NLP analysis dashboard.

        Panels:
            [0,0] Grammar error type breakdown (bar)
            [0,1] Vocabulary quality metrics (horizontal bar)
            [0,2] Semantic coherence per sentence pair (line)
            [1,0] NLP scores summary — grammar, coherence, AI score (bar)
            [1,1] Top repeated content words (horizontal bar)
            [1,2] AI feedback text box (text)

        plt.close(fig): Always called after savefig() — prevents memory
        accumulation when processing multiple videos.

        Returns:
            Path to saved dashboard PNG.
        """
        if any(d is None for d in [
            self._grammar_results,
            self._vocab_results,
            self._coherence_results,
            self._ai_feedback
        ]):
            raise RuntimeError(
                "generate_dashboard() requires all analysis modules to have run."
            )

        fig = plt.figure(figsize=(18, 11))
        fig.suptitle(
            "Phase 2 — NLP Analysis Dashboard | AI Interview Analyzer",
            fontsize=14, fontweight='bold', y=0.98
        )
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

        # ── Panel 1: Grammar error type breakdown ─────────────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        active_cats = {
            k: v for k, v in self._grammar_results["error_breakdown"].items() if v > 0
        }
        if active_cats:
            cat_colors = {
                "GRAMMAR": "#e74c3c", "TYPOGRAPHY": "#e67e22",
                "STYLE": "#f1c40f", "SPELLING": "#3498db", "OTHER": "#95a5a6"
            }
            bars = ax1.bar(
                list(active_cats.keys()), list(active_cats.values()),
                color=[cat_colors.get(k, "#bdc3c7") for k in active_cats]
            )
            for bar, val in zip(bars, active_cats.values()):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    str(val), ha='center', fontsize=9, fontweight='bold'
                )
        else:
            ax1.text(
                0.5, 0.5, "No grammar errors detected ✅",
                ha='center', va='center', transform=ax1.transAxes,
                fontsize=11, color='green'
            )
        ax1.set_title("Grammar Error Types", fontweight='bold', pad=10)
        ax1.set_ylabel("Error Count")
        ax1.tick_params(axis='x', labelsize=8)

        # ── Panel 2: Vocabulary quality ───────────────────────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        root_ttr_norm = min(
            self._vocab_results["root_ttr"] / VOCAB_ROOT_TTR_DISPLAY_MAX, 1.0
        )
        v_labels = ["Raw TTR", f"Root TTR\n(÷{VOCAB_ROOT_TTR_DISPLAY_MAX:.0f} norm)", "Lex Density"]
        v_values = [
            self._vocab_results["raw_ttr"],
            root_ttr_norm,
            self._vocab_results["lexical_density"]
        ]
        v_colors = ['#27ae60' if v >= 0.5 else '#e67e22' if v >= 0.3 else '#e74c3c'
                    for v in v_values]
        hbars = ax2.barh(v_labels, v_values, color=v_colors, height=0.5)
        ax2.set_xlim(0, 1.2)
        ax2.axvline(x=0.5, color='gray', linestyle='--', alpha=0.4)
        orig_vals = [
            self._vocab_results["raw_ttr"],
            self._vocab_results["root_ttr"],
            self._vocab_results["lexical_density"]
        ]
        for i, (bar, val, orig) in enumerate(zip(hbars, v_values, orig_vals)):
            ax2.text(val + 0.02, i, f"{orig:.3f}", va='center', fontsize=9, fontweight='bold')
        ax2.set_title("Vocabulary Quality", fontweight='bold', pad=10)
        ax2.set_xlabel("Normalized Score")

        # ── Panel 3: Semantic coherence per sentence pair ─────────────────────
        ax3 = fig.add_subplot(gs[0, 2])
        valid_coh = [
            s for s in self._coherence_results["per_pair_scores"] if s is not None
        ]
        if len(valid_coh) >= 2:
            x_vals = range(1, len(valid_coh) + 1)
            ax3.plot(x_vals, valid_coh, marker='o', color='#9b59b6',
                     linewidth=2, markersize=5, label='Pair similarity')
            ax3.axhline(
                y=COHERENCE_DRIFT_THRESHOLD, color='red', linestyle='--',
                alpha=0.6, label=f'Drift threshold ({COHERENCE_DRIFT_THRESHOLD})'
            )
            ax3.axhline(
                y=self._coherence_results["mean_coherence"], color='green',
                linestyle='--', alpha=0.6,
                label=f"Mean: {self._coherence_results['mean_coherence']}"
            )
            ax3.fill_between(
                x_vals, valid_coh, COHERENCE_DRIFT_THRESHOLD,
                where=[v < COHERENCE_DRIFT_THRESHOLD for v in valid_coh],
                alpha=0.2, color='red', label='Drift zone'
            )
            ax3.set_ylim(0, 1.05)
            ax3.set_xlabel("Sentence Pair Index")
            ax3.set_ylabel("Cosine Similarity")
            ax3.legend(fontsize=7)
        else:
            ax3.text(
                0.5, 0.5, "Insufficient sentences\nfor coherence plot",
                ha='center', va='center', transform=ax3.transAxes, fontsize=10
            )
        ax3.set_title("Semantic Coherence Flow", fontweight='bold', pad=10)

        # ── Panel 4: NLP scores summary ───────────────────────────────────────
        ax4 = fig.add_subplot(gs[1, 0])
        ai_score = (
            float(self._ai_feedback.get("communication_score", 0))
            if "error" not in self._ai_feedback else 0.0
        )
        score_labels = ["Grammar\nScore", "Coherence\nScore", "AI Comm.\nScore"]
        score_vals   = [
            self._grammar_results["grammar_score"],
            self._coherence_results["coherence_score_100"],
            ai_score
        ]
        bar_colors4 = [
            '#27ae60' if s >= 75 else '#e67e22' if s >= 50 else '#e74c3c'
            for s in score_vals
        ]
        ax4.bar(score_labels, score_vals, color=bar_colors4, width=0.5)
        ax4.set_ylim(0, 115)
        ax4.axhline(y=75, color='green', linestyle='--', alpha=0.3)
        ax4.axhline(y=50, color='orange', linestyle='--', alpha=0.3)
        for i, v in enumerate(score_vals):
            ax4.text(i, v + 1.5, f"{v:.1f}", ha='center', fontsize=10, fontweight='bold')
        ax4.set_title("NLP Score Summary", fontweight='bold', pad=10)
        ax4.set_ylabel("Score (0–100)")

        # ── Panel 5: Top repeated content words ───────────────────────────────
        ax5 = fig.add_subplot(gs[1, 1])
        if self._vocab_results["top_repeated_words"]:
            rep_data   = self._vocab_results["top_repeated_words"][:8]
            rep_words  = [item[0] for item in reversed(rep_data)]
            rep_counts = [item[1] for item in reversed(rep_data)]
            ax5.barh(rep_words, rep_counts, color='#3498db', height=0.6)
            ax5.set_xlabel("Frequency")
            for i, v in enumerate(rep_counts):
                ax5.text(v + 0.05, i, str(v), va='center', fontsize=9)
        else:
            ax5.text(
                0.5, 0.5, "No repeated\ncontent words",
                ha='center', va='center', transform=ax5.transAxes,
                fontsize=11, color='green'
            )
        ax5.set_title("Most Repeated Content Words", fontweight='bold', pad=10)

        # ── Panel 6: AI feedback text box ─────────────────────────────────────
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.axis('off')
        if "overall_summary" in self._ai_feedback:
            strengths_str = "\n".join(
                f"• {s[:55]}" for s in self._ai_feedback.get("strengths", [])[:2]
            )
            panel_text = (
                f"AI Score: {self._ai_feedback.get('communication_score', 'N/A')}/100\n"
                f"{'─' * 38}\n"
                f"{self._ai_feedback.get('overall_summary', '')[:180]}\n\n"
                f"Strengths:\n{strengths_str}\n\n"
                f"Priority Action:\n"
                f"{self._ai_feedback.get('priority_action', '')[:100]}"
            )
            ax6.text(
                0.04, 0.97, panel_text,
                transform=ax6.transAxes, fontsize=7.5,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(
                    boxstyle='round,pad=0.5',
                    facecolor='#fef9e7',
                    edgecolor='#f39c12',
                    alpha=0.9
                )
            )
        else:
            ax6.text(
                0.5, 0.5,
                "AI feedback unavailable\n(check .env file / error log)",
                ha='center', va='center', transform=ax6.transAxes,
                fontsize=10, color='gray'
            )
        ax6.set_title("AI Feedback Summary", fontweight='bold', pad=10)

        plt.savefig(self.chart_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)   # Always close — prevents memory accumulation

        self.logger.info(f"Dashboard saved → {self.chart_path}")
        return self.chart_path

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 9: Save Results
    # ──────────────────────────────────────────────────────────────────────────

    def save_results(self) -> dict:
        """
        Serialize all NLP pipeline outputs to nlp_results.json.

        What is NOT saved:
            - per_pair_scores list — kept for chart only, not needed by scoring engine
            - error_details (full error list) — too verbose, breakdown counts suffice
              (error_details remains accessible in memory via self._grammar_results)

        Returns:
            Final results dict (same as written to nlp_results.json).
        """
        nlp_output = {
            "phase"            : "2 — NLP Pipeline",
            "clean_transcript" : self._clean_text,
            "fillers_removed"  : self._fillers_removed,
            "artifacts_removed": len(self._repair_log),
            "grammar"          : {
                k: v for k, v in self._grammar_results.items()
                if k != "error_details"   # Too verbose for JSON
            },
            "vocabulary"       : self._vocab_results,
            "coherence"        : {
                k: v for k, v in self._coherence_results.items()
                if k != "per_pair_scores"  # Chart-only data
            },
            "ai_feedback"      : self._ai_feedback
        }

        save_json(nlp_output, self.results_path)
        self.logger.info(f"Results saved → {self.results_path}")
        return nlp_output

    # ──────────────────────────────────────────────────────────────────────────
    # ORCHESTRATOR — run()
    # ──────────────────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Execute the full NLP pipeline in strict dependency order.

        Order:
            load_audio_results()   → must run first (Phase 1 input)
            clean_transcript()     → depends on raw_transcript
            repair_artifacts()     → depends on clean_text
            analyze_grammar()      → depends on grammar_input (artifact-repaired)
            score_vocabulary()     → depends on clean_text (NOT grammar_input)
            analyze_coherence()    → depends on clean_text (NOT grammar_input)
            generate_ai_feedback() → depends on all modules above
            generate_dashboard()   → depends on all modules above
            save_results()         → serializes everything

        Returns:
            Final NLP results dict (same as written to nlp_results.json).
        """
        self.logger.info("=" * 60)
        self.logger.info("NLP PIPELINE — START")
        self.logger.info(f"Input  : {self.audio_results_path}")
        self.logger.info(f"Output : {self.output_dir}")
        self.logger.info("=" * 60)

        self.load_audio_results()
        self.clean_transcript()
        self.repair_artifacts()
        self.analyze_grammar()
        self.score_vocabulary()
        self.analyze_coherence()
        self.generate_ai_feedback()
        self.generate_dashboard()
        results = self.save_results()

        self.logger.info("=" * 60)
        self.logger.info("NLP PIPELINE — COMPLETE")
        self.logger.info(f"  Grammar score  : {results['grammar']['grammar_score']}/100")
        self.logger.info(f"  Root TTR       : {results['vocabulary']['root_ttr']}")
        self.logger.info(f"  Lex density    : {results['vocabulary']['lexical_density']}")
        self.logger.info(f"  Coherence      : {results['coherence']['coherence_score_100']}/100")
        ai_score = results['ai_feedback'].get('communication_score', 'N/A')
        self.logger.info(f"  AI score       : {ai_score}/100")
        self.logger.info(f"  Results JSON   : {self.results_path}")
        self.logger.info(f"  Dashboard PNG  : {self.chart_path}")
        self.logger.info("=" * 60)

        return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from config.settings import NLP_OUTPUT_DIR, AUDIO_OUTPUT_DIR

    parser = argparse.ArgumentParser(
        description="NLP Pipeline — Phase 2 of AI Interview Analyzer"
    )
    parser.add_argument(
        "--audio",
        default=os.path.join(AUDIO_OUTPUT_DIR, "audio_results.json"),
        help="Path to audio_results.json from Phase 1."
    )
    parser.add_argument(
        "--output",
        default=NLP_OUTPUT_DIR,
        help=f"Directory to save outputs. Default: {NLP_OUTPUT_DIR}"
    )
    args = parser.parse_args()

    pipeline = NLPPipeline(
        audio_results_path=args.audio,
        output_dir=args.output
    )
    pipeline.run()