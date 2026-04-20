# %%


# %%
import language_tool_python
import spacy
from groq import Groq
print("Phase 2 dependencies: ✓")

# %%
# ═══════════════════════════════════════════════════════════════════
# PHASE 2 — NLP PIPELINE
# AI Interview Analyzer | Chethan Chirag M | BCA 6th Sem | MIT FGC
# Input  : C:\Users\Chinm\output\audio_results.json
# Output : C:\Users\Chinm\output\nlp_results.json
#          C:\Users\Chinm\output\nlp_dashboard.png
# ═══════════════════════════════════════════════════════════════════

import json
import re
import os
import warnings
import logging
import numpy as np
import spacy
import language_tool_python
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from groq import Groq

# ─── Suppress noisy Java/LanguageTool logs ───────────────────────
warnings.filterwarnings("ignore")
logging.getLogger("language_tool_python").setLevel(logging.ERROR)

# ─── CONFIGURATION ───────────────────────────────────────────────
RESULTS_PATH   = r"C:\Users\Chinm\output\audio_results.json"
NLP_OUT_PATH   = r"C:\Users\Chinm\output\nlp_results.json"
CHART_PATH     = r"C:\Users\Chinm\output\nlp_dashboard.png"
GROQ_API_KEY   = "your_groq_api_key_here"   # ← Replace this

# ─── Technical terms to whitelist (suppress false positives) ─────
# LanguageTool will flag "Whisper", "spaCy", "MediaPipe" as errors.
# Add any domain-specific terms that should not be counted as errors.
TECH_WHITELIST = {
    "whisper", "mediapipe", "opencv", "spacy", "groq", "llama",
    "ffmpeg", "bca", "pca", "streamlit", "fastapi", "jupyter",
    "numpy", "librosa", "pytorch", "tensorflow", "anaconda",
    "mediapie", "api", "nlp", "ml", "ai", "mit", "fgc"
}

# ─── LOAD PHASE 1 RESULTS ────────────────────────────────────────
with open(RESULTS_PATH, 'r', encoding='utf-8') as f:
    audio_data = json.load(f)

raw_transcript = audio_data["transcript"]
print("✅ Phase 1 results loaded")
print(f"   Words in transcript : {len(raw_transcript.split())}")
print(f"   Gross WPM           : {audio_data['wpm_pause']['gross_wpm']}")
print(f"   Filler ratio        : {audio_data['fillers']['filler_ratio_%']}%")
print(f"\n📄 Raw transcript preview:")
print(f"   {raw_transcript[:300]}...")

# %%
# ═══════════════════════════════════════════════════════════════════
# MODULE 1 — TRANSCRIPT CLEANER
# Purpose : Remove fillers + self-corrections → clean text for NLP
# Why     : Grammar/vocab/coherence tools break on "um like so uh"
# Rule    : SCORE first (done in Phase 1), CLEAN now for downstream
# ═══════════════════════════════════════════════════════════════════

# ─── Filler patterns to remove from transcript ───────────────────
# Using word boundaries (\b) to avoid removing "like" inside "likely"
FILLER_PATTERNS = [
    r'\bum+\b', r'\buh+\b', r'\bhmm+\b', r'\byeah\b',
    r'\byep\b',  r'\bok\b', r'\bokay\b', r'\blike\b',
    r'\bbasically\b', r'\bactually\b', r'\bright\b',
    r'\byou know\b', r'\bi mean\b', r'\bkind of\b',
    r'\bsort of\b', r'\bliterally\b', r'\bso\b'
]

def clean_transcript(text: str) -> tuple[str, int]:
    """
    Cleans raw Whisper transcript for NLP analysis.
    
    Steps:
    1. Lowercase for uniform processing
    2. Remove self-corrections  (e.g. "I was — I mean I am" → "I am")
    3. Remove filler words
    4. Normalize whitespace
    5. Capitalize sentence starts
    
    Returns:
        cleaned_text (str)  : Processed transcript
        removed_count (int) : Number of filler tokens removed
    """
    cleaned = text

    # ── Step 2: Self-correction removal ──────────────────────────
    # Pattern: captures "word — i mean/sorry/actually replacement"
    # Keeps the correction, discards the original slip
    cleaned = re.sub(
        r'\b\w+\s*[-–—]\s*(?:i mean|i meant|sorry|actually|no wait)\s+',
        '', cleaned
    )
    
    # ── Step 3: Filler removal ────────────────────────────────────
    removed_count = 0
    for pattern in FILLER_PATTERNS:
        found = re.findall(pattern, cleaned, flags=re.IGNORECASE)
        removed_count += len(found)
        cleaned = re.sub(pattern, ' ', cleaned, flags=re.IGNORECASE)
    
    # ── Step 4: Normalize whitespace + stray punctuation ─────────
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    cleaned = re.sub(r'\s([?.!,;:])', r'\1', cleaned)   # "word ." → "word."
    cleaned = re.sub(r'([?.!])\s*([?.!])+', r'\1', cleaned)  # "word.." → "word."
    
    # ── Step 5: Capitalize after sentence boundaries ─────────────
# Step 5: Light cleanup only — don't re-case, already preserved
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned, removed_count


# ─── Run cleaner ─────────────────────────────────────────────────
clean_text, fillers_removed = clean_transcript(raw_transcript)

print("✅ MODULE 1 COMPLETE — Transcript Cleaner")
print(f"   Fillers removed     : {fillers_removed}")
print(f"   Clean word count    : {len(clean_text.split())}")
print(f"\n📄 Clean transcript preview:")
print(f"   {clean_text[:400]}...")

# %%
# ═══════════════════════════════════════════════════════════════════
# MODULE 1B — WHISPER ARTIFACT REPAIR
#
# Problem: Whisper produces artifacts that LanguageTool misreads
# as grammar errors. These are transcription failures, not your
# grammar mistakes. We must clean them before grammar analysis.
#
# Artifacts we fix:
#   1. Repeated phrases  — "I recently worked on I recently worked on"
#   2. Orphaned fragments — "Processing MP4." (no subject, no verb)
#   3. Impossible starts  — sentences starting with a verb/noun with
#                           no subject that don't connect to anything
#
# Important: We log every removal so the output is transparent.
# We are NOT hiding errors — we are separating Whisper noise from
# genuine language quality.
# ═══════════════════════════════════════════════════════════════════

def repair_whisper_artifacts(text: str) -> tuple[str, list]:
    """
    Detects and removes Whisper-specific transcription artifacts.
    
    Returns:
        repaired_text (str)   : Cleaned text for grammar/NLP analysis
        repair_log (list)     : List of what was removed and why
    """
    repair_log = []
    repaired   = text

    # ── Fix 1: Repeated phrase removal ───────────────────────────
    # Pattern: any sequence of 3+ words repeated back-to-back
    # "I recently worked on I recently worked on" → "I recently worked on"
    # We use a sliding window regex approach.
    repeat_pattern = re.compile(
        r'\b(.{15,80}?)\s+\1\b',   # 15–80 char phrase repeated immediately
        re.IGNORECASE
    )
    for match in repeat_pattern.finditer(repaired):
        repair_log.append({
            "type"   : "repeated_phrase",
            "removed": match.group(0),
            "kept"   : match.group(1)
        })
    repaired = repeat_pattern.sub(r'\1', repaired)

    # ── Fix 2: Orphaned fragment removal ─────────────────────────
    # A fragment sentence is < 4 words and starts with a non-pronoun,
    # non-article word — a strong signal it's a Whisper insertion.
    # Example: "Processing MP4." / "Extracting audio."
    sentences_raw = re.split(r'(?<=[.!?])\s+', repaired)
    filtered_sents = []
    for sent in sentences_raw:
        words = sent.strip().split()
        if len(words) < 4:
            # Check if it starts with a gerund (verb+ing) — classic Whisper artifact
            if words and re.match(r'\b\w+ing\b', words[0], re.IGNORECASE):
                repair_log.append({
                    "type"   : "orphaned_fragment",
                    "removed": sent.strip(),
                    "reason" : "Short gerund-start fragment — likely Whisper artifact"
                })
                continue   # Skip this sentence
        filtered_sents.append(sent)
    repaired = ' '.join(filtered_sents)

    # ── Fix 3: Normalize leftover double spaces / punctuation ─────
    repaired = re.sub(r'\s+', ' ', repaired).strip()
    repaired = re.sub(r'\s([?.!,;:])', r'\1', repaired)

    return repaired, repair_log


# ─── Run artifact repair ─────────────────────────────────────────
grammar_input_text, repair_log = repair_whisper_artifacts(clean_text)

print("✅ MODULE 1B COMPLETE — Whisper Artifact Repair")
print(f"   Artifacts removed   : {len(repair_log)}")
for item in repair_log:
    print(f"   [{item['type']}] removed: \"{item['removed'][:70]}\"")

print(f"\n📄 Grammar-ready text preview:")
print(f"   {grammar_input_text[:400]}...")

# %%
# ═══════════════════════════════════════════════════════════════════
# MODULE 2 — GRAMMAR ANALYZER (LanguageTool — local, Java-managed)
#
# How it works internally:
#   - language_tool_python auto-starts a Java server on first call
#   - You interact only with Python functions — Java is invisible
#   - Sends cleaned text → gets Match objects back
#   - Each Match: ruleId, message, category, replacements, context
#
# What we measure:
#   - Total grammar errors (after whitelist filtering)
#   - Error density = errors per 100 words (normalized metric)
#   - Error type breakdown (GRAMMAR / TYPOGRAPHY / STYLE / OTHER)
#
# ⚠️  First call takes ~15 seconds (Java startup). Normal behavior.
# ═══════════════════════════════════════════════════════════════════

print("⏳ Initializing LanguageTool (first call: ~15 sec Java startup)...")

lt_tool = language_tool_python.LanguageTool('en-US')
raw_matches = lt_tool.check(grammar_input_text)

print(f"   Raw matches found   : {len(raw_matches)}")

# ─── Filter false positives ──────────────────────────────────────
# LanguageTool flags technical terms as spelling/grammar errors.
# We check the actual error token against our whitelist.
def is_false_positive(match, whitelist: set) -> bool:
    try:
        # Extract the specific error text from context
        start = match.offsetInContext
        end   = start + match.errorLength
        error_token = match.context[start:end].lower().strip()
        return error_token in whitelist
    except Exception:
        return False

filtered_matches = [
    m for m in raw_matches
    if not is_false_positive(m, TECH_WHITELIST)
]

print(f"   After whitelist filter: {len(filtered_matches)} real errors")

# ─── Categorize errors by type ───────────────────────────────────
# LanguageTool provides a .category field on each match.
# We bucket into 4 buckets. Everything unknown → OTHER.
KNOWN_CATEGORIES = {"GRAMMAR", "TYPOGRAPHY", "STYLE", "SPELLING"}

error_buckets = {cat: [] for cat in KNOWN_CATEGORIES}
error_buckets["OTHER"] = []

# ─── Category normalization map ──────────────────────────────────
# LanguageTool's actual category values vary (e.g. "GRAMMAR",
# "grammar", "Possible Typo", "Punctuation"). Normalize them.
CATEGORY_MAP = {
    "grammar"          : "GRAMMAR",
    "possible typo"    : "SPELLING",
    "typos"            : "SPELLING",
    "spelling"         : "SPELLING",
    "typography"       : "TYPOGRAPHY",
    "punctuation"      : "TYPOGRAPHY",
    "style"            : "STYLE",
    "plain english"    : "STYLE",
    "redundancy"       : "STYLE",
    "collocations"     : "GRAMMAR",
    "confused words"   : "GRAMMAR",
}


# Replace the existing for loop with this:
for match in filtered_matches:
    raw_cat = (match.category or "other").lower().strip()
    normalized = CATEGORY_MAP.get(raw_cat, "OTHER").upper()
    target = normalized if normalized in KNOWN_CATEGORIES else "OTHER"
    error_buckets[target].append({
        "rule_id"     : match.rule_id,
        "message"     : match.message,
        "suggestions" : match.replacements[:3] if match.replacements else [],
        "context"     : match.context[:100],
        "raw_category": match.category   # Keep original for debugging
    })

# ─── Compute metrics ─────────────────────────────────────────────
total_words_clean = len(clean_text.split())
total_errors      = len(filtered_matches)
# Error density: normalized per 100 words so short/long transcripts are comparable
error_density     = round((total_errors / total_words_clean) * 100, 2) if total_words_clean > 0 else 0

# Grammar score: start at 100, penalize 8 points per error per 100 words
# Clamped to [0, 100]. Rationale: 3 errors/100 words = ~76 score = acceptable
grammar_score = round(max(0.0, 100.0 - (error_density * 8.0)), 1)

grammar_results = {
    "total_errors"               : total_errors,
    "error_density_per_100_words": error_density,
    "grammar_score"              : grammar_score,
    "error_breakdown"            : {cat: len(errs) for cat, errs in error_buckets.items()},
    "error_details"              : error_buckets
}

# ─── Release LanguageTool (frees Java process memory) ────────────
lt_tool.close()

print(f"\n✅ MODULE 2 COMPLETE — Grammar Analyzer")
print(f"   Total errors        : {total_errors}")
print(f"   Error density       : {error_density} per 100 words")
print(f"   Grammar score       : {grammar_score}/100")
print(f"   Breakdown           : { {k:v for k,v in grammar_results['error_breakdown'].items() if v > 0} }")

# %%
print(dir(match))

# %%
# ═══════════════════════════════════════════════════════════════════
# MODULE 3 — VOCABULARY SCORER (spaCy)
#
# Why we exclude stopwords:
#   "the cat sat on the mat" → raw TTR = 5/6 = 0.83 (misleading)
#   Content words only: "cat sat mat" → TTR = 1.0 (correct picture)
#
# Root TTR formula: unique_words / sqrt(total_words)
#   → Corrects for the fact that longer texts naturally have lower TTR
#   → Makes scores comparable regardless of transcript length
#
# Lexical Density: content words / all words
#   → Low density = lots of filler/function words = shallow speech
#   → Target range for interviews: 0.45 – 0.60
# ═══════════════════════════════════════════════════════════════════

nlp = spacy.load("en_core_web_sm")
doc = nlp(clean_text)

# ─── Extract content tokens (no stopwords, punctuation, spaces) ──
content_tokens = [
    token for token in doc
    if not token.is_stop
    and not token.is_punct
    and not token.is_space
    and token.is_alpha
    and len(token.text) > 1      # skip single-char tokens
]

all_words    = [t.text.lower() for t in content_tokens]
unique_words = set(all_words)

total_content  = len(all_words)
total_unique   = len(unique_words)

# ─── Metrics ─────────────────────────────────────────────────────
raw_ttr   = round(total_unique / total_content, 4) if total_content > 0 else 0
root_ttr  = round(total_unique / (total_content ** 0.5), 4) if total_content > 0 else 0

all_tokens_no_punct = [t for t in doc if not t.is_punct and not t.is_space]
lex_density = round(len(content_tokens) / len(all_tokens_no_punct), 4) if all_tokens_no_punct else 0

avg_word_len = round(sum(len(w) for w in all_words) / total_content, 2) if total_content > 0 else 0

# ─── Top repeated content words ──────────────────────────────────
word_freq = {}
for w in all_words:
    word_freq[w] = word_freq.get(w, 0) + 1

top_repeated = sorted(
    [(w, c) for w, c in word_freq.items() if c > 1],
    key=lambda x: x[1], reverse=True
)[:10]

vocab_results = {
    "total_content_words" : total_content,
    "unique_content_words": total_unique,
    "raw_ttr"             : raw_ttr,
    "root_ttr"            : root_ttr,
    "lexical_density"     : lex_density,
    "avg_word_length"     : avg_word_len,
    "top_repeated_words"  : top_repeated,
    "interpretation"      : {
        "root_ttr_band"  : "high" if root_ttr > 6 else "medium" if root_ttr > 4 else "low",
        "lex_dens_band"  : "good" if 0.45 <= lex_density <= 0.65 else "low" if lex_density < 0.45 else "high"
    }
}

print("✅ MODULE 3 COMPLETE — Vocabulary Scorer")
print(f"   Content words       : {total_content}")
print(f"   Unique words        : {total_unique}")
print(f"   Raw TTR             : {raw_ttr}  (raw, length-biased)")
print(f"   Root TTR            : {root_ttr}  (corrected, use this)")
print(f"   Lexical density     : {lex_density}  (target: 0.45–0.65)")
print(f"   Avg word length     : {avg_word_len} chars")
print(f"   Top repeated        : {top_repeated[:5]}")

# %%
# ═══════════════════════════════════════════════════════════════════
# MODULE 4 — SEMANTIC COHERENCE (spaCy sentence vectors)
#
# What is cosine similarity?
#   Every sentence becomes a vector (list of ~96 numbers) via spaCy.
#   Vectors close together in space = similar meaning.
#   cosine similarity = 1.0 means identical meaning
#                     = 0.0 means completely unrelated
#                     < 0.3 = topic drift (we flag these)
#
# ⚠️  HONEST LIMITATION (must state in final report):
#   We use en_core_web_sm which has smaller, averaged vectors.
#   This gives relative comparisons, not clinical accuracy.
#   For production use → en_core_web_md or sentence-transformers.
#   For this project level → sm is sufficient and honest.
# ═══════════════════════════════════════════════════════════════════

# ─── Sentence segmentation ───────────────────────────────────────
# spaCy's sentence segmenter uses punctuation + syntactic cues.
# We filter out very short fragments (< 5 words) as they
# don't carry enough semantic content for meaningful comparison.
sentences = [
    sent.text.strip()
    for sent in doc.sents
    if len(sent.text.strip().split()) >= 5
]

print(f"   Sentences found (≥5 words): {len(sentences)}")

# ─── Compute pairwise adjacent similarity ────────────────────────
coherence_scores = []
drift_points     = []
DRIFT_THRESHOLD  = 0.30   # Below this = topic jump

if len(sentences) >= 2:
    for i in range(len(sentences) - 1):
        vec_a = nlp(sentences[i])
        vec_b = nlp(sentences[i + 1])
        
        # Only compute if both sentences have valid vectors
        if vec_a.vector_norm > 0 and vec_b.vector_norm > 0:
            sim = round(float(vec_a.similarity(vec_b)), 4)
            coherence_scores.append(sim)
            
            if sim < DRIFT_THRESHOLD:
                drift_points.append({
                    "at_sentence_index": i + 1,
                    "similarity_score" : sim,
                    "from_sentence"    : sentences[i][:70] + "...",
                    "to_sentence"      : sentences[i + 1][:70] + "..."
                })
        else:
            # Not enough lexical content to vectorize (very rare)
            coherence_scores.append(None)
    
    # Filter None values before computing stats
    valid_scores = [s for s in coherence_scores if s is not None]
    mean_coh = round(float(np.mean(valid_scores)), 3) if valid_scores else 0
    min_coh  = round(float(np.min(valid_scores)), 3) if valid_scores else 0
    std_coh  = round(float(np.std(valid_scores)), 3) if valid_scores else 0
else:
    valid_scores = []
    mean_coh, min_coh, std_coh = 0, 0, 0
    print("   ⚠️  Too few sentences for coherence analysis (need ≥ 2 with ≥5 words each)")

coherence_results = {
    "num_sentences"        : len(sentences),
    "mean_coherence"       : mean_coh,
    "min_coherence"        : min_coh,
    "std_coherence"        : std_coh,
    "coherence_score_100"  : round(mean_coh * 100, 1),
    "num_drift_points"     : len(drift_points),
    "drift_points"         : drift_points,
    "per_pair_scores"      : coherence_scores,
    "disclaimer"           : (
        "Scores computed with en_core_web_sm averaged word vectors. "
        "Use for relative comparison only, not absolute thresholds."
    )
}

print(f"\n✅ MODULE 4 COMPLETE — Semantic Coherence")
print(f"   Mean coherence      : {mean_coh}  (0=random, 1=identical)")
print(f"   Min coherence       : {min_coh}")
print(f"   Topic drift points  : {len(drift_points)}")
if drift_points:
    for dp in drift_points:
        print(f"   ↳ Drift at sentence {dp['at_sentence_index']}: score={dp['similarity_score']}")

# %%
# ═══════════════════════════════════════════════════════════════════
# MODULE 5 — AI FEEDBACK GENERATION (Groq API → Llama 3 70B)
#
# Design principle (IMPORTANT):
#   We do NOT send raw transcript to the AI and ask it to "analyze".
#   That is vague, uncontrolled, and produces inconsistent output.
#
#   Instead: we send structured metrics as JSON.
#   The AI's ONLY job is to convert numbers → natural language.
#   Analysis was done by our deterministic modules above.
#
# Why structured output (JSON response)?
#   So Phase 4 (Scoring Engine) can parse it programmatically.
#   Free-form text = unparseable. JSON = reliable.
#
# temperature=0.3: Low randomness → consistent, professional tone.
# ═══════════════════════════════════════════════════════════════════

# ─── Build the metrics payload to send ───────────────────────────
metrics_payload = {
    "audio_metrics": {
        "gross_wpm"              : audio_data["wpm_pause"]["gross_wpm"],
        "net_wpm"                : audio_data["wpm_pause"]["net_wpm"],
        "total_pauses"           : sum(audio_data["wpm_pause"]["pause_counts"].values()),
        "long_pauses_count"      : audio_data["wpm_pause"]["pause_counts"].get("long", 0),
        "filler_ratio_percent"   : audio_data["fillers"]["filler_ratio_%"],
        "filler_words_used"      : audio_data["fillers"]["filler_counts"],
        "pitch_variation_percent": audio_data["pitch"]["variation_score_%"],
        "pitch_mean_hz"          : audio_data["pitch"]["pitch_mean_hz"]
    },
    "nlp_metrics": {
        "grammar_errors"         : grammar_results["total_errors"],
        "error_density_per_100w" : grammar_results["error_density_per_100_words"],
        "grammar_score"          : grammar_results["grammar_score"],
        "error_types"            : grammar_results["error_breakdown"],
        "vocabulary_root_ttr"    : vocab_results["root_ttr"],
        "lexical_density"        : vocab_results["lexical_density"],
        "avg_word_length"        : vocab_results["avg_word_length"],
        "semantic_coherence"     : coherence_results["mean_coherence"],
        "topic_drift_points"     : coherence_results["num_drift_points"]
    }
}

# ─── System prompt: defines AI's role precisely ──────────────────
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

# ─── Call Groq API ────────────────────────────────────────────────
client = Groq(api_key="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")
ai_feedback = {}

print("⏳ Calling Groq API (llama-3.3-70b-versatile)...")

try:
    response = client.chat.completions.create(
        model = "llama-3.3-70b-versatile",
        messages    = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": USER_PROMPT}
        ],
        temperature = 0.3,
        max_tokens  = 1000
    )
    
    raw_text = response.choices[0].message.content.strip()
    
    # Strip markdown code fences if model added them despite instructions
    raw_text = re.sub(r'^```(?:json)?\s*', '', raw_text)
    raw_text = re.sub(r'\s*```$', '', raw_text).strip()
    
    ai_feedback = json.loads(raw_text)
    
    print(f"\n✅ MODULE 5 COMPLETE — AI Feedback Generated")
    print(f"   Communication score : {ai_feedback.get('communication_score', 'N/A')}/100")
    print(f"   Strengths found     : {len(ai_feedback.get('strengths', []))}")
    print(f"   Improvement areas   : {len(ai_feedback.get('improvement_areas', []))}")
    print(f"   Priority action     : {ai_feedback.get('priority_action', 'N/A')}")

except json.JSONDecodeError as e:
    # Model returned malformed JSON — save raw for debugging
    print(f"⚠️  JSON parse failed: {e}")
    print(f"   Raw response (first 400 chars): {raw_text[:400]}")
    ai_feedback = {"error": "json_parse_failed", "raw_response": raw_text}

except Exception as e:
    print(f"⚠️  Groq API error: {e}")
    print("   Check: API key correct? Internet available? Quota exceeded?")
    ai_feedback = {"error": str(e)}

# %%
# ═══════════════════════════════════════════════════════════════════
# SAVE — Compile all Phase 2 outputs into nlp_results.json
# This file is the direct input to Phase 3 (Video Pipeline)
# and Phase 4 (Scoring Engine).
# ═══════════════════════════════════════════════════════════════════

nlp_results = {
    "phase"              : "2 — NLP Pipeline",
    "clean_transcript"   : clean_text,
    "fillers_removed"    : fillers_removed,
    "grammar"            : grammar_results,
    "vocabulary"         : vocab_results,
    "coherence"          : coherence_results,
    "ai_feedback"        : ai_feedback
}

os.makedirs(os.path.dirname(NLP_OUT_PATH), exist_ok=True)
with open(NLP_OUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(nlp_results, f, indent=2, ensure_ascii=False)

print(f"✅ nlp_results.json saved → {NLP_OUT_PATH}")
print(f"\n📊 Phase 2 Summary:")
print(f"   Grammar errors      : {grammar_results['total_errors']} ({grammar_results['error_density_per_100_words']}/100 words)")
print(f"   Grammar score       : {grammar_results['grammar_score']}/100")
print(f"   Root TTR            : {vocab_results['root_ttr']}")
print(f"   Lexical density     : {vocab_results['lexical_density']}")
print(f"   Coherence (mean)    : {coherence_results['mean_coherence']}")
print(f"   AI score            : {ai_feedback.get('communication_score', 'N/A')}/100")

# %%
# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION — NLP Dashboard (6-panel chart)
# Saved to: C:\Users\Chinm\output\nlp_dashboard.png
# ═══════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 11))
fig.suptitle(
    "Phase 2 — NLP Analysis Dashboard | AI Interview Analyzer",
    fontsize=14, fontweight='bold', y=0.98
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

# ── Panel 1: Grammar Error Type Breakdown ────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
active_cats  = {k: v for k, v in grammar_results["error_breakdown"].items() if v > 0}
if active_cats:
    cat_colors = {"GRAMMAR":"#e74c3c","TYPOGRAPHY":"#e67e22","STYLE":"#f1c40f",
                  "SPELLING":"#3498db","OTHER":"#95a5a6"}
    bars = ax1.bar(
        list(active_cats.keys()),
        list(active_cats.values()),
        color=[cat_colors.get(k,"#bdc3c7") for k in active_cats]
    )
    for bar, val in zip(bars, active_cats.values()):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 str(val), ha='center', fontsize=9, fontweight='bold')
else:
    ax1.text(0.5, 0.5, "No grammar errors\ndetected ✅",
             ha='center', va='center', transform=ax1.transAxes, fontsize=11, color='green')
ax1.set_title("Grammar Error Types", fontweight='bold', pad=10)
ax1.set_ylabel("Error Count")
ax1.tick_params(axis='x', labelsize=8)

# ── Panel 2: Vocabulary Quality ───────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
v_labels = ["Raw TTR", "Root TTR\n(÷100 norm)", "Lex Density"]
root_ttr_norm = min(vocab_results["root_ttr"] / 10.0, 1.0)  # Normalize root TTR to 0-1 for display
v_values = [vocab_results["raw_ttr"], root_ttr_norm, vocab_results["lexical_density"]]
v_colors = ['#27ae60' if v >= 0.5 else '#e67e22' if v >= 0.3 else '#e74c3c' for v in v_values]
hbars = ax2.barh(v_labels, v_values, color=v_colors, height=0.5)
ax2.set_xlim(0, 1.2)
ax2.axvline(x=0.5, color='gray', linestyle='--', alpha=0.4)
for i, (bar, val) in enumerate(zip(hbars, v_values)):
    # Show original values in labels, not normalized
    orig = [vocab_results["raw_ttr"], vocab_results["root_ttr"], vocab_results["lexical_density"]][i]
    ax2.text(val + 0.02, i, f"{orig:.3f}", va='center', fontsize=9, fontweight='bold')
ax2.set_title("Vocabulary Quality", fontweight='bold', pad=10)
ax2.set_xlabel("Normalized Score")

# ── Panel 3: Semantic Coherence per Sentence Pair ────────────────
ax3 = fig.add_subplot(gs[0, 2])
valid_coh = [s for s in coherence_results["per_pair_scores"] if s is not None]
if len(valid_coh) >= 2:
    x_vals = range(1, len(valid_coh) + 1)
    ax3.plot(x_vals, valid_coh, marker='o', color='#9b59b6',
             linewidth=2, markersize=5, label='Pair similarity')
    ax3.axhline(y=DRIFT_THRESHOLD, color='red', linestyle='--',
                alpha=0.6, label=f'Drift threshold ({DRIFT_THRESHOLD})')
    ax3.axhline(y=coherence_results["mean_coherence"], color='green',
                linestyle='--', alpha=0.6,
                label=f'Mean: {coherence_results["mean_coherence"]}')
    ax3.fill_between(x_vals, valid_coh, DRIFT_THRESHOLD,
                     where=[v < DRIFT_THRESHOLD for v in valid_coh],
                     alpha=0.2, color='red', label='Drift zone')
    ax3.set_ylim(0, 1.05)
    ax3.set_xlabel("Sentence Pair Index")
    ax3.set_ylabel("Cosine Similarity")
    ax3.legend(fontsize=7)
else:
    ax3.text(0.5, 0.5, "Insufficient sentences\nfor coherence plot",
             ha='center', va='center', transform=ax3.transAxes, fontsize=10)
ax3.set_title("Semantic Coherence Flow", fontweight='bold', pad=10)

# ── Panel 4: NLP Scores Summary ───────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
score_labels = ["Grammar\nScore", "Coherence\nScore", "AI Comm.\nScore"]
score_vals   = [
    grammar_results["grammar_score"],
    coherence_results["coherence_score_100"],
    float(ai_feedback.get("communication_score", 0)) if "error" not in ai_feedback else 0
]
bar_colors4 = ['#27ae60' if s >= 75 else '#e67e22' if s >= 50 else '#e74c3c' for s in score_vals]
ax4.bar(score_labels, score_vals, color=bar_colors4, width=0.5)
ax4.set_ylim(0, 115)
ax4.axhline(y=75, color='green', linestyle='--', alpha=0.3, label='Good threshold')
ax4.axhline(y=50, color='orange', linestyle='--', alpha=0.3, label='Average threshold')
for i, v in enumerate(score_vals):
    ax4.text(i, v + 1.5, f"{v:.1f}", ha='center', fontsize=10, fontweight='bold')
ax4.set_title("NLP Score Summary", fontweight='bold', pad=10)
ax4.set_ylabel("Score (0–100)")
ax4.legend(fontsize=7)

# ── Panel 5: Top Repeated Words ───────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
if vocab_results["top_repeated_words"]:
    rep_data   = vocab_results["top_repeated_words"][:8]
    rep_words  = [item[0] for item in reversed(rep_data)]
    rep_counts = [item[1] for item in reversed(rep_data)]
    ax5.barh(rep_words, rep_counts, color='#3498db', height=0.6)
    ax5.set_title("Most Repeated Content Words", fontweight='bold', pad=10)
    ax5.set_xlabel("Frequency")
    for i, v in enumerate(rep_counts):
        ax5.text(v + 0.05, i, str(v), va='center', fontsize=9)
else:
    ax5.text(0.5, 0.5, "No repeated\ncontent words",
             ha='center', va='center', transform=ax5.transAxes, fontsize=11, color='green')
    ax5.set_title("Repeated Content Words", fontweight='bold', pad=10)

# ── Panel 6: AI Feedback Text Box ────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')
if "overall_summary" in ai_feedback:
    strengths_str = "\n".join(f"• {s[:55]}" for s in ai_feedback.get("strengths", [])[:2])
    panel_text = (
        f"AI Score: {ai_feedback.get('communication_score', 'N/A')}/100\n"
        f"{'─'*38}\n"
        f"{ai_feedback.get('overall_summary','')[:180]}\n\n"
        f"Strengths:\n{strengths_str}\n\n"
        f"Priority Action:\n{ai_feedback.get('priority_action','')[:100]}"
    )
    ax6.text(0.04, 0.97, panel_text,
             transform=ax6.transAxes, fontsize=7.5,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                       edgecolor='#f39c12', alpha=0.9))
else:
    ax6.text(0.5, 0.5, "AI feedback unavailable\n(check API key / error log)",
             ha='center', va='center', transform=ax6.transAxes,
             fontsize=10, color='gray')
ax6.set_title("AI Feedback Summary", fontweight='bold', pad=10)

plt.savefig(CHART_PATH, dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print(f"\n✅ Dashboard saved → {CHART_PATH}")
print("\n" + "═"*55)
print("  🎉  PHASE 2 — NLP PIPELINE COMPLETE")
print("═"*55)
print(f"  Output : {NLP_OUT_PATH}")
print(f"  Chart  : {CHART_PATH}")
print("  Ready for Phase 3 → Video Pipeline (MediaPipe + OpenCV)")
print("═"*55)


