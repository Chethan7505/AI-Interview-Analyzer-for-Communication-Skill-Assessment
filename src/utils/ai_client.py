"""
AI Feedback Client — Fallback Chain
=====================================
Groq (llama-3.3-70b-versatile)
  ↓ on failure
Gemini (gemini-2.0-flash)
  ↓ on failure
RuleBasedFeedbackGenerator (offline — always works)

Design Rules:
  - Every result is labeled with its source ("groq" / "gemini" / "rule_based")
  - No fake confidence/emotion claims anywhere
  - API failures are caught silently — caller always gets a result
  - Rule-based output is honest: labeled as heuristic, not AI-generated

Used by: nlp_pipeline.py (Phase 2) and scoring_engine.py (Phase 4)
"""

import json
import os
import re
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv(encoding="utf-8-sig")  # BOM fix for Windows VS Code .env
except ImportError:
    pass  # dotenv optional; keys can be set as real env vars

try:
    from src.utils.logger import get_logger
except ImportError:
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    from src.utils.logger import get_logger


# ============================================================================
# SHARED PROMPT BUILDER
# ============================================================================

def _build_feedback_prompt(transcript: str, metrics: dict) -> str:
    """
    Shared prompt used by Groq and Gemini.
    Instructs the model to return only structured JSON — no prose.
    """
    return f"""You are evaluating a job interview answer. Analyse ONLY content quality and communication structure.
DO NOT evaluate audio quality, video, or anything beyond the text.

Transcript (first 600 chars):
{transcript[:600]}

Context metrics:
- Grammar score : {metrics.get('grammar_score', 'N/A')}/100
- Coherence score: {metrics.get('coherence_score', 'N/A')}/100
- Net WPM        : {metrics.get('net_wpm', 'N/A')}

Return ONLY a valid JSON object with these exact keys (no preamble, no markdown fences):
{{
  "score": <integer 0-100>,
  "content_strengths": ["<strength1>", "<strength2>"],
  "content_gaps": ["<gap1>", "<gap2>"],
  "star_method_used": <true or false>,
  "specificity_level": "<low | medium | high>",
  "recommendation": "<one actionable sentence>"
}}"""


def _parse_json_response(raw: str) -> dict:
    """
    Robustly parse JSON from model response.
    Strips markdown code fences if present, then falls back to regex extraction.
    """
    # Remove ```json ... ``` fences
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Last resort: find the first {...} block
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Could not parse JSON from response: {raw[:200]}")


# ============================================================================
# GROQ CLIENT
# ============================================================================

class GroqClient:
    """
    Groq API — llama-3.3-70b-versatile.
    14,400 req/day on free tier. Fastest (LPU, ~500 tok/s). No card required.
    """

    MODEL = "llama-3.3-70b-versatile"
    URL   = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.logger  = get_logger("groq_client")

    def generate_feedback(self, transcript: str, metrics: dict) -> dict:
        if not self.api_key:
            raise EnvironmentError("GROQ_API_KEY not set or empty.")

        import requests  # local import — keeps startup fast when not needed

        prompt   = _build_feedback_prompt(transcript, metrics)
        payload  = {
            "model":    self.MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 600,
            "temperature": 0.3,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        resp = requests.post(self.URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()

        content = resp.json()["choices"][0]["message"]["content"]
        result  = _parse_json_response(content)
        self.logger.info(f"Groq response: score={result.get('score')} | "
                         f"STAR={result.get('star_method_used')}")
        return result


# ============================================================================
# GEMINI CLIENT
# ============================================================================

class GeminiClient:
    """
    Google Gemini API — gemini-2.0-flash.
    Used as fallback when Groq fails. Free tier, no card required.
    """

    MODEL = "gemini-2.0-flash"

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.logger  = get_logger("gemini_client")

    @property
    def url(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.MODEL}:generateContent?key={self.api_key}"
        )

    def generate_feedback(self, transcript: str, metrics: dict) -> dict:
        if not self.api_key:
            raise EnvironmentError("GEMINI_API_KEY not set or empty.")

        import requests

        prompt  = _build_feedback_prompt(transcript, metrics)
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
        }

        resp = requests.post(self.url, json=payload, timeout=30)
        resp.raise_for_status()

        content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        result  = _parse_json_response(content)
        self.logger.info(f"Gemini response: score={result.get('score')} | "
                         f"STAR={result.get('star_method_used')}")
        return result


# ============================================================================
# RULE-BASED GENERATOR (offline, always works)
# ============================================================================

class RuleBasedFeedbackGenerator:
    """
    Deterministic, heuristic feedback generator.
    No API. No randomness. Clearly labeled as rule_based in output.

    Covers:
      - STAR method detection (keyword markers)
      - Specificity detection (numbers, timeframes)
      - Score derivation from grammar + coherence signals
    """

    # STAR method linguistic markers (surface heuristics — not semantic)
    _STAR_MARKERS = {
        "situation": [
            "when i was", "in my project", "during my",
            "i was working on", "in college", "in my course",
            "for one of my", "in one of my", "we were building",
            "i was studying", "in my final year",
        ],
        "task": [
            "i was responsible", "my role was", "i had to",
            "i needed to", "the goal was", "the requirement was",
            "i was asked", "we needed to", "the task was",
        ],
        "action": [
            "i did", "i implemented", "i created", "i used",
            "i wrote", "i built", "i developed", "i designed",
            "i learned", "i researched", "i applied", "i fixed",
            "i decided", "i chose", "i started", "i worked",
        ],
        "result": [
            "as a result", "which led to", "i managed to",
            "the outcome", "it worked", "we completed",
            "i learned", "i got", "which helped", "that improved",
            "successfully", "in the end", "finally",
        ],
    }

    def generate_feedback(self, transcript: str, metrics: dict) -> dict:
        grammar   = float(metrics.get("grammar_score",   70))
        coherence = float(metrics.get("coherence_score", 50))
        wpm       = float(metrics.get("net_wpm",        130))

        # Blended score: grammar (40%) + coherence (40%) + pace-adjusted WPM (20%)
        pace_score = min((wpm / 155.0) * 100, 100)  # 155 WPM ≈ ideal
        score = round(grammar * 0.40 + coherence * 0.40 + pace_score * 0.20)

        # STAR detection
        text_lower  = transcript.lower()
        star_hits   = {
            comp: any(marker in text_lower for marker in markers)
            for comp, markers in self._STAR_MARKERS.items()
        }
        star_count = sum(star_hits.values())
        star_used  = star_count >= 3  # needs at least 3 of 4 components

        # Specificity detection
        has_numbers   = bool(re.search(r"\b\d+(?:[.,]\d+)?[%$kmb]?\b", transcript))
        has_timeframe = bool(re.search(
            r"\b(month|week|year|quarter|day|hour|sprint|cycle)\b", text_lower
        ))
        specificity = (
            "high"   if has_numbers and has_timeframe else
            "medium" if has_numbers or has_timeframe else
            "low"
        )

        # Strengths
        strengths = []
        if grammar >= 80:   strengths.append("Clear and grammatically correct language")
        if coherence >= 65: strengths.append("Answer maintains logical flow")
        if star_used:       strengths.append("Answer follows a structured format")
        if has_numbers:     strengths.append("Uses specific data or measurable outcomes")
        if has_timeframe:   strengths.append("References concrete timeframes")

        # Gaps
        gaps = []
        if not star_used:
            missing = [c for c, hit in star_hits.items() if not hit]
            gaps.append(
                f"No clear structure detected (missing STAR components: "
                f"{', '.join(missing)}). Use Situation-Task-Action-Result."
            )
        if not has_numbers:
            gaps.append("Lacks specific numbers or measurable outcomes — quantify impact.")
        if coherence < 50:
            gaps.append("Answer drifts across topics — stay focused on one clear story.")
        if grammar < 70:
            gaps.append("Grammar errors detected — slow down and structure sentences carefully.")

        return {
            "score":              int(score),
            "content_strengths":  strengths[:2],
            "content_gaps":       gaps[:2],
            "star_method_used":   star_used,
            "star_components_hit":star_hits,
            "specificity_level":  specificity,
            "recommendation":     (
                "Structure your answer using STAR and include at least one "
                "specific, quantifiable outcome to make your answer memorable."
            ),
            "source": "rule_based",  # CRITICAL: honest labeling — not AI output
        }


# ============================================================================
# UNIFIED CLIENT (fallback chain)
# ============================================================================

class AIFeedbackClient:
    """
    Public interface. Returns feedback regardless of API availability.

    Fallback chain:
      Groq  →  Gemini  →  RuleBasedFeedbackGenerator

    Source is always recorded in the returned dict under "source" key.
    This allows the dashboard to display: "AI feedback (Groq)" vs
    "Heuristic feedback (rule-based)" — no silent faking.

    Environment controls:
      ENABLE_API_FALLBACK=true/false   — set to false to skip APIs entirely
    """

    def __init__(self):
        self.logger     = get_logger("ai_feedback_client")
        self.groq       = GroqClient()
        self.gemini     = GeminiClient()
        self.rule_based = RuleBasedFeedbackGenerator()

    def generate(self, transcript: str, metrics: dict) -> dict:
        """
        Args:
            transcript: cleaned interview answer text
            metrics:    dict with grammar_score, coherence_score, net_wpm
        Returns:
            feedback dict with source label
        """
        use_api = os.getenv("ENABLE_API_FALLBACK", "true").strip().lower() == "true"

        if use_api:
            # ── Try Groq ──────────────────────────────────────────────────
            try:
                result = self.groq.generate_feedback(transcript, metrics)
                result["source"] = "groq"
                self.logger.info("AI feedback source: Groq ✓")
                return result
            except Exception as e:
                safe_msg = str(e).replace(self.api_key, "***")
                self.logger.warning(f"Groq failed: {type(e).__name__}: {safe_msg}")

            # ── Try Gemini ────────────────────────────────────────────────
            try:
                result = self.gemini.generate_feedback(transcript, metrics)
                result["source"] = "gemini"
                self.logger.info("AI feedback source: Gemini ✓")
                return result
            except Exception as e:
                # Sanitize: strip key from URL before logging
                safe_msg = str(e).replace(self.api_key, "***")
                self.logger.warning(f"Gemini failed: {type(e).__name__}: {safe_msg}")

        # ── Rule-based fallback (always works) ────────────────────────────
        self.logger.info("AI feedback source: rule_based (offline fallback)")
        return self.rule_based.generate_feedback(transcript, metrics)


# ============================================================================
# QUICK TEST (run directly: python src/utils/ai_client.py)
# ============================================================================

if __name__ == "__main__":
    test_transcript = (
        "When I was working at my previous company as a backend developer, "
        "I was responsible for reducing our API response time. "
        "I implemented Redis caching and optimised our database queries. "
        "As a result, we reduced latency by 40% within two sprints. "
        "The outcome was that our customer satisfaction score improved from 72 to 89."
    )
    test_metrics = {
        "grammar_score":   88.0,
        "coherence_score": 72.0,
        "net_wpm":         145.0,
    }

    client = AIFeedbackClient()
    result = client.generate(test_transcript, test_metrics)

    print("\n── AI Feedback Result ──────────────────────────")
    print(f"Source        : {result.get('source')}")
    print(f"Score         : {result.get('score')}/100")
    print(f"STAR used     : {result.get('star_method_used')}")
    print(f"Specificity   : {result.get('specificity_level')}")
    print(f"Strengths     : {result.get('content_strengths')}")
    print(f"Gaps          : {result.get('content_gaps')}")
    print(f"Recommendation: {result.get('recommendation')}")
    print("────────────────────────────────────────────────\n")