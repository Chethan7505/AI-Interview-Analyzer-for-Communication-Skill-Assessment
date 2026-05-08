import json, pathlib
from collections import Counter

print("=" * 60)
print("NLP RESULTS — LAST 5 SESSIONS")
print("=" * 60)

results = sorted(
    pathlib.Path("output").rglob("nlp_results.json"),
    key=lambda p: p.stat().st_mtime, reverse=True
)[:5]

for p in results:
    data = json.loads(p.read_text(encoding="utf-8"))
    coh  = data.get("coherence", {})
    gram = data.get("grammar", {})
    voc  = data.get("vocabulary", {})
    transcript = data.get("clean_transcript", "")
    print(f"FILE: {p}")
    print(f"  transcript_words  : {len(transcript.split())}")
    print(f"  num_sentences     : {coh.get('num_sentences')}")
    print(f"  coherence_score   : {coh.get('coherence_score_100')}")
    print(f"  num_drift_points  : {coh.get('num_drift_points')}")
    print(f"  grammar_score     : {gram.get('grammar_score')}")
    print(f"  root_ttr          : {voc.get('root_ttr')}")
    print(f"  lexical_density   : {voc.get('lexical_density')}")
    print()

print("=" * 60)
print("QUESTIONS.JSON ANALYSIS")
print("=" * 60)

data = json.loads(pathlib.Path("config/questions.json").read_text(encoding="utf-8"))
questions = data.get("questions", [])
diff  = Counter(q.get("difficulty") for q in questions)
types = Counter(t for q in questions for t in q.get("types", []))

print(f"Total questions : {len(questions)}")
print(f"Difficulty      : {dict(diff)}")
print(f"Types           : {dict(types)}")
print()
print("EASY questions:")
for q in questions:
    if q.get("difficulty") == "easy":
        print(f"  [{q['id']}] {q['question'][:80]}")

print()
print("SCORING ENGINE — NLP sub-weights")
import sys
sys.path.insert(0, ".")
from config.settings import NLP_SUB_WEIGHTS, SCORING_WEIGHTS
print(f"  Top-level NLP weight : {SCORING_WEIGHTS['nlp']}")
print(f"  NLP sub-weights      : {NLP_SUB_WEIGHTS}")
