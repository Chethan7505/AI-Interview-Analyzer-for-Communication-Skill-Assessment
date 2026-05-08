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

def _build_prompt(
    jd_text: str,
    cv_text: str,
    difficulty: str = "mix",
    question_types: list = None,
) -> str:
    difficulty_map = {
        "easy":   "Ask simple, fundamental questions. No work experience required. Focus on concepts, motivation, and college projects.",
        "medium": "Ask questions about technical fundamentals with practical application. College projects or internships are sufficient context.",
        "hard":   "Ask questions that require deeper technical understanding — system design basics, algorithm complexity, security fundamentals. Still appropriate for a final-year student.",
        "mix":    "Vary difficulty: 2 easy (fundamentals/motivation), 2 medium (applied concepts), 1 hard (deeper technical). All appropriate for a final-year BCA student with no full-time work experience.",
    }
    difficulty_instruction = difficulty_map.get(difficulty, difficulty_map["mix"])

    if question_types:
        type_instruction = (
            f"Focus primarily on these question types: {', '.join(question_types)}. "
            f"Each question must be a hybrid of at least 2 types."
        )
    else:
        type_instruction = "Use a balanced mix of behavioral, technical, and HR questions."

    return f"""You are interviewing a final-year BCA (Bachelor of Computer Applications) student for their first job or internship.

These are FRESHERS with no full-time work experience. They have:
- College projects and assignments
- Basic knowledge of programming, databases, networking, OOP
- Possibly internships or hackathon experience
- Academic knowledge of CS fundamentals

Generate exactly {NUM_QUESTIONS} interview questions appropriate for this level.

Difficulty instruction: {difficulty_instruction}
Type instruction: {type_instruction}

Rules:
- NEVER ask about "previous company", "your team at work", or assume work experience
- Frame behavioral questions around college projects, assignments, or learning experiences
- Technical questions should test fundamentals, not advanced system design
- Each question should be answerable in 90-150 seconds
- Provide 3-5 keywords that a strong answer should contain

JOB DESCRIPTION (first 1500 chars):
{jd_text[:1500]}

CANDIDATE BACKGROUND (first 1500 chars):
{cv_text[:1500]}

Return ONLY a valid JSON array. No preamble, no markdown fences.
Format:
[
  {{
    "id": "Q1",
    "question": "<full question text>",
    "types": ["behavioral", "technical"],
    "focus_skill": "<primary skill this tests>",
    "time_limit_seconds": 120,
    "difficulty": "easy",
    "answer_keywords": ["keyword1", "keyword2", "keyword3"]
  }}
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

def _generate_groq(
    jd_text: str, cv_text: str,
    difficulty: str = "mix", question_types: list = None
) -> list:
    import requests
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set")

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model":       "llama-3.3-70b-versatile",
            "messages":    [{"role": "user", "content": _build_prompt(
                jd_text, cv_text, difficulty, question_types
            )}],
            "max_tokens":  1400,
            "temperature": 0.6,
        },
        timeout=45,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return _parse_questions(content, "groq")


def _generate_gemini(
    jd_text: str, cv_text: str,
    difficulty: str = "mix", question_types: list = None
) -> list:
    import requests
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set")

    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"gemini-2.0-flash:generateContent?key={api_key}")

    resp = requests.post(
        url,
        json={
            "contents": [{"parts": [{"text": _build_prompt(
                jd_text, cv_text, difficulty, question_types
            )}]}],
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 1400},
        },
        timeout=45,
    )
    resp.raise_for_status()
    content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_questions(content, "gemini")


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
            "answer_keywords":    item.get("answer_keywords", []),  # NEW
            "source":             source,
        })

    if len(questions) < NUM_QUESTIONS:
        raise ValueError(f"Only {len(questions)} questions returned, need {NUM_QUESTIONS}")

    return questions


def _generate_rule_based(jd_text: str, cv_text: str) -> list:
    """Rule-based question selector using keyword matching from config/questions.json."""
    questions = []
    
    try:
        with open(QUESTIONS_JSON, "r", encoding="utf-8") as f:
            raw = json.load(f)
            # questions.json has {"meta": {...}, "questions": [...]}
            # We need only the list under "questions" key
            config_questions = raw.get("questions", []) if isinstance(raw, dict) else raw
    except (FileNotFoundError, json.JSONDecodeError):
        logger.warning(f"Could not load {QUESTIONS_JSON}")
        config_questions = []

    if not config_questions:
        return [{
            "id": "Q1",
            "question": "Tell us about your experience with the technologies mentioned in the job description.",
            "types": ["behavioral", "technical"],
            "focus_skill": "general",
            "time_limit_seconds": 180,
            "difficulty": "medium",
            "source": "rule_based",
        }]

    # Extract keywords from JD and CV for scoring
    jd_lower = jd_text.lower()
    cv_lower = cv_text.lower()

    scored = []
    for q in config_questions:
        score = 0
        # questions.json uses "skills" field, not "keywords"
        keywords = q.get("skills", q.get("keywords", []))
        for kw in keywords:
            if kw.lower() in jd_lower:
                score += 2
            if kw.lower() in cv_lower:
                score += 1
        scored.append((score, q))

    scored.sort(key=lambda x: x[0], reverse=True)

    for i, (score, q) in enumerate(scored[:NUM_QUESTIONS]):
        # Derive focus_skill from skills list since questions.json has no focus_skill field
        skills_list = q.get("skills", [])
        focus = skills_list[0] if skills_list else "general"
        questions.append({
            "id":                 q.get("id", f"Q{i+1}"),
            "question":           q.get("question", ""),
            "types":              q.get("types", ["behavioral"]),
            "focus_skill":        focus,
            "time_limit_seconds": int(q.get("time_limit_seconds", 150)),
            "difficulty":         q.get("difficulty", "medium"),
            "answer_keywords":    skills_list[:4],
            "source":             "rule_based",
        })

    return questions


def generate_questions(
    jd_text: str,
    cv_text: str,
    use_api: Optional[bool] = None,
    difficulty: str = "mix",
    question_types: Optional[list] = None,
) -> list:
    if use_api is None:
        use_api = os.getenv("ENABLE_API_FALLBACK", "true").lower() == "true"

    if use_api:
        try:
            questions = _generate_groq(jd_text, cv_text, difficulty, question_types)
            logger.info(f"Questions generated via Groq ✓")
            return questions
        except Exception as e:
            safe = str(e).replace(os.getenv("GROQ_API_KEY", ""), "***")
            logger.warning(f"Groq failed: {safe}")

        try:
            questions = _generate_gemini(jd_text, cv_text, difficulty, question_types)
            logger.info(f"Questions generated via Gemini ✓")
            return questions
        except Exception as e:
            safe = str(e).replace(os.getenv("GEMINI_API_KEY", ""), "***")
            logger.warning(f"Gemini failed: {safe}")

    questions = _generate_rule_based(jd_text, cv_text)
    logger.info(f"Questions generated via rule-based selector")
    return questions