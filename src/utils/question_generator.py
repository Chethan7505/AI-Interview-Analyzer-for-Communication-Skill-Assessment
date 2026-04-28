"""
question_generator.py — JD + CV Aware Question Generator
=========================================================
Generates 5 personalised interview questions from a job description and CV.

Fallback chain (same pattern as ai_client.py):
  Groq (llama-3.3-70b-versatile)
    ↓ fails
  Gemini (gemini-2.0-flash)
    ↓ fails
  Rule-based selector from config/questions.json
    (keyword match against JD text — still personalised, just less nuanced)

Output format (always, regardless of source):
  [
    {
      "id": "Q1",
      "question": "...",
      "types": ["behavioral", "technical"],
      "focus_skill": "React / Node.js",
      "time_limit_seconds": 180,
      "source": "groq" | "gemini" | "rule_based"
    },
    ...  (5 total)
  ]
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(encoding="utf-8-sig")
except ImportError:
    pass

from src.utils.logger import get_logger

logger = get_logger("question_generator")

QUESTIONS_JSON = PROJECT_ROOT / "config" / "questions.json"
NUM_QUESTIONS  = 5


# ============================================================================
# PROMPT BUILDER
# ============================================================================

def _build_prompt(jd_text: str, cv_text: str) -> str:
    return f"""You are an experienced technical interviewer.

Given the job description and candidate CV below, generate exactly {NUM_QUESTIONS} interview questions.

difficulty_instruction = {
    "easy":   "Make questions straightforward with clear expected structure.",
    "medium": "Use real-world scenarios requiring specific examples.",
    "hard":   "Use high-pressure, technically demanding questions.",
    "mix":    "Vary difficulty: 1 easy, 2 medium, 2 hard.",
}.get(difficulty, "")

type_instruction = (
    f"Focus primarily on these question types: {', '.join(question_types)}."
    if question_types else "Use a balanced mix of behavioral, technical, and HR questions."
)

Rules:
- Each question must be a hybrid of at least 2 types from: behavioral, technical, HR
- Questions must directly reference skills, technologies, or experiences from BOTH the JD and CV
- Vary difficulty: 2 easy, 2 medium, 1 hard
- Each question should be answerable in 90-180 seconds
- Do NOT ask generic questions — every question must be specific to THIS candidate and THIS role

JOB DESCRIPTION (first 1500 chars):
{jd_text[:1500]}

CANDIDATE CV (first 1500 chars):
{cv_text[:1500]}

Respond ONLY with a valid JSON array. No preamble, no markdown fences.
Format:
[
  {{
    "id": "Q1",
    "question": "<full question text>",
    "types": ["behavioral", "technical"],
    "focus_skill": "<primary skill this tests>",
    "time_limit_seconds": 120,
    "difficulty": "easy"
  }},
  ... (exactly {NUM_QUESTIONS} items)
]"""


def _parse_questions(raw: str, source: str) -> list:
    """Parse and validate the model's JSON response."""
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            raise ValueError(f"Could not parse JSON from response: {raw[:200]}")

    if not isinstance(data, list):
        raise ValueError("Response is not a JSON array")

    questions = []
    for i, item in enumerate(data[:NUM_QUESTIONS]):
        questions.append({
            "id":                 item.get("id", f"Q{i+1}"),
            "question":           item.get("question", ""),
            "types":              item.get("types", ["behavioral"]),
            "focus_skill":        item.get("focus_skill", "general"),
            "time_limit_seconds": int(item.get("time_limit_seconds", 150)),
            "difficulty":         item.get("difficulty", "medium"),
            "source":             source,
        })

    if len(questions) < NUM_QUESTIONS:
        raise ValueError(f"Only {len(questions)} questions returned, need {NUM_QUESTIONS}")

    return questions


# ============================================================================
# GROQ CLIENT
# ============================================================================

def _generate_groq(jd_text: str, cv_text: str) -> list:
    import requests
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set")

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model":       "llama-3.3-70b-versatile",
            "messages":    [{"role": "user", "content": _build_prompt(jd_text, cv_text)}],
            "max_tokens":  1200,
            "temperature": 0.6,
        },
        timeout=45,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return _parse_questions(content, "groq")


# ============================================================================
# GEMINI CLIENT
# ============================================================================

def _generate_gemini(jd_text: str, cv_text: str) -> list:
    import requests
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set")

    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"gemini-2.0-flash:generateContent?key={api_key}")

    resp = requests.post(
        url,
        json={
            "contents": [{"parts": [{"text": _build_prompt(jd_text, cv_text)}]}],
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 1200},
        },
        timeout=45,
    )
    resp.raise_for_status()
    content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_questions(content, "gemini")


# ============================================================================
# RULE-BASED SELECTOR
# ============================================================================

def _generate_rule_based(jd_text: str, cv_text: str) -> list:
    """
    Keyword-match questions from the bank against JD + CV text.
    Always returns exactly NUM_QUESTIONS questions.
    Source: rule_based.
    """
    if not QUESTIONS_JSON.exists():
        raise FileNotFoundError(f"Question bank not found: {QUESTIONS_JSON}")

    bank = json.loads(QUESTIONS_JSON.read_text(encoding="utf-8"))
    all_q = bank["questions"]

    combined_text = (jd_text + " " + cv_text).lower()

    def _relevance(q: dict) -> float:
        score = 0.0
        for skill in q.get("skills", []):
            if skill.lower() in combined_text:
                score += 1.0
        # Prefer hybrid questions (multiple types)
        score += len(q.get("types", [])) * 0.3
        return score

    # Sort by relevance, pick top NUM_QUESTIONS
    scored = sorted(all_q, key=_relevance, reverse=True)
    selected = scored[:NUM_QUESTIONS]

    # If bank has fewer than needed, pad with random picks
    if len(selected) < NUM_QUESTIONS:
        remaining = [q for q in all_q if q not in selected]
        selected += remaining[:NUM_QUESTIONS - len(selected)]

    return [
        {
            "id":                 f"Q{i+1}",
            "question":           q["question"],
            "types":              q.get("types", ["behavioral"]),
            "focus_skill":        q["skills"][0] if q.get("skills") else "general",
            "time_limit_seconds": q.get("time_limit_seconds", 150),
            "difficulty":         q.get("difficulty", "medium"),
            "source":             "rule_based",
        }
        for i, q in enumerate(selected[:NUM_QUESTIONS])
    ]


# ============================================================================
# PUBLIC INTERFACE
# ============================================================================

def generate_questions(
    jd_text: str,
    cv_text: str,
    use_api: Optional[bool] = None,
    difficulty: str = "mix",
    question_types: Optional[list] = None,
) -> list:
    """
    Generate NUM_QUESTIONS personalised interview questions.

    Args:
        jd_text:  extracted job description text
        cv_text:  extracted CV/resume text
        use_api:  override ENABLE_API_FALLBACK env var if provided

    Returns:
        list of question dicts, each with id, question, types, focus_skill,
        time_limit_seconds, difficulty, source
    """
    if use_api is None:
        use_api = os.getenv("ENABLE_API_FALLBACK", "true").lower() == "true"

    if use_api:
        try:
            questions = _generate_groq(jd_text, cv_text)
            logger.info(f"Questions generated via Groq ✓ ({len(questions)} questions)")
            return questions
        except Exception as e:
            safe = str(e).replace(os.getenv("GROQ_API_KEY", ""), "***")
            logger.warning(f"Groq failed: {safe}")

        try:
            questions = _generate_gemini(jd_text, cv_text)
            logger.info(f"Questions generated via Gemini ✓ ({len(questions)} questions)")
            return questions
        except Exception as e:
            safe = str(e).replace(os.getenv("GEMINI_API_KEY", ""), "***")
            logger.warning(f"Gemini failed: {safe}")

    questions = _generate_rule_based(jd_text, cv_text)
    logger.info(f"Questions generated via rule-based selector ({len(questions)} questions)")
    return questions