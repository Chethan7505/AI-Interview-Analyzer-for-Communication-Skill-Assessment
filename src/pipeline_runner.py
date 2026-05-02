"""
pipeline_runner.py — Single-Answer Full Pipeline Orchestrator
=============================================================
Runs Audio → NLP → Video → Scoring for ONE interview answer.
Called by job_queue.py for each question in a session.

This module knows the method call sequence for each pipeline class.
If your pipeline classes have a run() method, replace the individual
method calls with pipeline.run() and it will work identically.

Expected pipeline class signatures (from Phase 1-3 implementation):
  AudioPipeline(video_path: str, output_dir: str)
    .extract_audio()
    .transcribe()
    .analyze_wpm_and_pauses()
    .detect_fillers()
    .detect_nonlexical_fillers()
    .analyze_pitch()
    .generate_dashboard()
    .save_results()

  NLPPipeline(audio_results_path: str, output_dir: str)
    .load_audio_results()
    .clean_transcript()
    .repair_artifacts()
    .analyze_grammar()
    .score_vocabulary()
    .analyze_coherence()
    .generate_ai_feedback()
    .generate_dashboard()
    .save_results()

  VideoPipeline(video_path: str, output_dir: str)
    .process_frames()   [calls _compute_scores() internally]
    .generate_dashboard()
    .save_results()

  ScoringEngine(audio_json, nlp_json, video_json, output_dir, question_id)
    .run() → dict
"""

import sys
import os
from pathlib import Path

# Ensure project root is in path regardless of where this is called from
root = str(Path(__file__).resolve().parent.parent)
if root not in sys.path:
        sys.path.insert(0, root)

from src.utils.logger import get_logger

logger = get_logger("pipeline_runner")


def run_full_pipeline(
    video_path: str,
    question_id: str,
    session_output_dir: str,
) -> dict:
    """
    Run all four pipeline phases for one interview answer.

    Args:
        video_path:          path to the recorded answer video (mp4 / webm)
        question_id:         e.g. "Q1", "Q2" — used for output file naming
        session_output_dir:  base dir for this session, e.g. output/sessions/sess_abc

    Returns:
        result dict from ScoringEngine.run()

    Raises:
        RuntimeError if any pipeline phase fails
    """
    # Convert to absolute path immediately — protects against cwd changes
    video_path = str(Path(video_path).resolve())

    base = Path(session_output_dir) / question_id
    audio_out = str(base / "audio")
    nlp_out   = str(base / "nlp")
    video_out = str(base / "video")
    final_out = str(base / "final")

    audio_json = str(Path(audio_out) / "audio_results.json")
    nlp_json   = str(Path(nlp_out)   / "nlp_results.json")
    video_json = str(Path(video_out) / "video_results.json")

    logger.info(f"[{question_id}] Starting full pipeline for: {video_path}")

    # ── Phase 1: Audio ────────────────────────────────────────────────────────
    try:
        from src.audio_pipeline import AudioPipeline
        audio = AudioPipeline(video_path, audio_out)

        # Try unified run() first, fall back to individual methods
        if hasattr(audio, "run"):
            audio.run()
        else:
            audio.extract_audio()
            audio.transcribe()
            audio.analyze_wpm_and_pauses()
            audio.detect_fillers()
            audio.detect_nonlexical_fillers()
            audio.analyze_pitch()
            audio.generate_dashboard()
            audio.save_results()

        logger.info(f"[{question_id}] Phase 1 (Audio) ✓")
    except Exception as e:
        raise RuntimeError(f"[{question_id}] Audio pipeline failed: {e}") from e

    # ── Phase 2: NLP ──────────────────────────────────────────────────────────
    try:
        from src.nlp_pipeline import NLPPipeline
        nlp = NLPPipeline(audio_json, nlp_out)

        if hasattr(nlp, "run"):
            nlp.run()
        else:
            nlp.load_audio_results()
            nlp.clean_transcript()
            nlp.repair_artifacts()
            nlp.analyze_grammar()
            nlp.score_vocabulary()
            nlp.analyze_coherence()
            nlp.generate_ai_feedback()
            nlp.generate_dashboard()
            nlp.save_results()

        logger.info(f"[{question_id}] Phase 2 (NLP) ✓")
    except Exception as e:
        raise RuntimeError(f"[{question_id}] NLP pipeline failed: {e}") from e

    # ── Phase 3: Video ────────────────────────────────────────────────────────
    try:
        from src.video_pipeline import VideoPipeline
        video = VideoPipeline(video_path, video_out)

        if hasattr(video, "run"):
            video.run()
        else:
            video.process_frames()
            video.generate_dashboard()
            video.save_results()

        logger.info(f"[{question_id}] Phase 3 (Video) ✓")
    except Exception as e:
        raise RuntimeError(f"[{question_id}] Video pipeline failed: {e}") from e

    # ── Phase 4: Scoring ──────────────────────────────────────────────────────
    try:
        from src.scoring_engine import ScoringEngine
        engine = ScoringEngine(
            audio_results_path=audio_json,
            nlp_results_path=nlp_json,
            video_results_path=video_json,
            output_dir=final_out,
            question_id=question_id,
        )
        result = engine.run()
        logger.info(f"[{question_id}] Phase 4 (Scoring) ✓ → {result['final_score']}/100")
        # After engine.run() returns result:
        result["_question_keywords"] = []  # will be set by caller
        result["_transcript"] = ""         # will be set by caller
        return result
    except Exception as e:
        raise RuntimeError(f"[{question_id}] Scoring engine failed: {e}") from e