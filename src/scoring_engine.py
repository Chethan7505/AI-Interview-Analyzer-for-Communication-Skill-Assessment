"""
Scoring Engine — Phase 4
========================
Combines audio_results.json + nlp_results.json + video_results.json
into a unified, explainable communication score.

Design Principles (non-negotiable):
  - Every sub-score has a documented, deterministic scoring function
  - No black-box scoring. All weights are in config/settings.py
  - Feedback is rule-based (no API calls in this module)
  - Supports both single-answer and multi-answer session aggregation

Entry:
  python src/scoring_engine.py
  python src/scoring_engine.py --audio output/audio/audio_results.json \\
                               --nlp   output/nlp/nlp_results.json     \\
                               --video output/video/video_results.json \\
                               --question-id Q1
"""

import argparse
from datetime import datetime
from operator import sub
from pathlib import Path
from typing import Optional

import matplotlib
from regex import sub
matplotlib.use("Agg")  # non-interactive — safe on Windows + headless servers
import matplotlib.pyplot as plt
import numpy as np

try:
    from config.settings import (
        SCORING_WEIGHTS,
        AUDIO_SUB_WEIGHTS,
        NLP_SUB_WEIGHTS,
        VIDEO_SUB_WEIGHTS,
        OUTPUT_DIRS,
    )
    from src.utils.logger import get_logger
    from src.utils.file_utils import load_json, save_json, ensure_dir
except ImportError:
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from config.settings import (
        SCORING_WEIGHTS,
        AUDIO_SUB_WEIGHTS,
        NLP_SUB_WEIGHTS,
        VIDEO_SUB_WEIGHTS,
        OUTPUT_DIRS,
    )
    from src.utils.logger import get_logger
    from src.utils.file_utils import load_json, save_json, ensure_dir


# ============================================================================
# SCORING ENGINE
# ============================================================================

class ScoringEngine:
    """
    Loads the three pipeline JSONs, computes normalized 0-100 sub-scores per
    metric, aggregates into dimension scores (audio / nlp / video), and
    produces a weighted final communication score.

    All scoring functions are piecewise-linear. Every breakpoint is commented.
    """

    def __init__(
        self,
        audio_results_path: str,
        nlp_results_path: str,
        video_results_path: str,
        output_dir: Optional[str] = None,
        question_id: str = "Q1",
    ):
        self.audio_path  = Path(audio_results_path)
        self.nlp_path    = Path(nlp_results_path)
        self.video_path  = Path(video_results_path)
        self.output_dir  = Path(output_dir or OUTPUT_DIRS["final"])
        self.question_id = question_id
        self.logger      = get_logger("scoring_engine")

        self.audio_data: dict = {}
        self.nlp_data:   dict = {}
        self.video_data: dict = {}

    # -------------------------------------------------------------------------
    # DATA LOADING
    # -------------------------------------------------------------------------

    def load_results(self) -> None:
        self.logger.info("Loading pipeline results...")
        for label, path in [("audio", self.audio_path), ("nlp", self.nlp_path),
                             ("video", self.video_path)]:
            if not path.exists():
                raise FileNotFoundError(
                    f"{label} results not found at {path}. "
                    f"Run the {label} pipeline first."
                )
        self.audio_data = load_json(str(self.audio_path))
        self.nlp_data   = load_json(str(self.nlp_path))
        self.video_data = load_json(str(self.video_path))
        self.logger.info("All three pipeline results loaded.")

    # -------------------------------------------------------------------------
    # INTERNAL HELPER — generic piecewise-linear scorer
    # -------------------------------------------------------------------------

    @staticmethod
    def _pw(value: float, pts: list) -> float:
        """
        Piecewise-linear scorer.
        pts = [(x0,y0), (x1,y1), ...] ordered by x ascending.
        Values outside range are clamped to the nearest endpoint y-value.
        """
        if value <= pts[0][0]:
            return float(pts[0][1])
        if value >= pts[-1][0]:
            return float(pts[-1][1])
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            if x0 <= value <= x1:
                t = (value - x0) / (x1 - x0)
                return round(y0 + t * (y1 - y0), 1)
        return float(pts[-1][1])

    # =========================================================================
    # AUDIO SUB-SCORES
    # =========================================================================

    def _score_speech_rate(self, net_wpm: float) -> float:
        """
        Interview WPM target: 120-160 (Toastmasters / interview coaching consensus).
        <80  : sounds uncertain / underprepared
        80-120: slow but followable
        120-160: ideal band
        160-200: too fast, comprehension drops
        >200 : very difficult to follow
        """
        return self._pw(net_wpm, [
            (60,  30.0), (100, 65.0), (140, 100.0),
            (170, 95.0), (200, 70.0), (240, 40.0),
        ])

    def _score_pauses(self, pause_data: dict, total_duration: float) -> float:
        """
        Long pauses (>2s) signal hesitation / memory failure in interviews.
        Short/medium pauses are natural thinking beats — not penalised heavily.

        Scoring:
          base 90 pts
          − long_ratio × 40   (long pauses proportion)
          − excess_density × 2 (too many pauses relative to speech length, capped 15)
        """
        if not pause_data or total_duration <= 0:
            return 70.0  # neutral — no data available

        short  = int(pause_data.get("short",  0))
        medium = int(pause_data.get("medium", 0))
        long_  = int(pause_data.get("long",   0))
        total  = short + medium + long_

        if total == 0:
            return 92.0  # very fluent

        long_ratio      = long_ / total
        long_penalty    = long_ratio * 40.0
        expected        = total_duration / 10.0      # 1 pause per 10s is normal
        excess          = max(0, total - expected)
        density_penalty = min(excess * 2.0, 15.0)

        return max(round(90.0 - long_penalty - density_penalty, 1), 15.0)

    def _score_fillers(self, filler_rate_pct: float) -> float:
        """
        filler_rate = (filler_count / word_count) × 100
        ≤1%:  Excellent  (95)
        1-3%: Good       (95→75)
        3-5%: Noticeable (75→50)
        5-8%: Distracting(50→25)
        >8%:  Poor
        """
        return self._pw(filler_rate_pct, [
            (0.0, 95.0), (1.0, 95.0), (3.0, 75.0),
            (5.0, 50.0), (8.0, 25.0), (12.0, 10.0),
        ])

    def _score_pitch_variation(self, pitch_var_pct: float) -> float:
        """
        Pitch variation = expressiveness / engagement signal.
        <5%:  monotone — disengaged
        15-30%: ideal — expressive without being erratic
        >50%: excessive — sounds nervous or theatrical
        """
        return self._pw(pitch_var_pct, [
            (0.0,  40.0), (5.0,  52.0), (15.0, 82.0),
            (25.0, 97.0), (35.0, 90.0), (55.0, 60.0), (75.0, 35.0),
        ])

    def compute_audio_score(self) -> dict:
        a = self.audio_data

        # Nested under wpm_pause
        wpm_block    = a.get("wpm_pause", {})
        net_wpm      = float(wpm_block.get("net_wpm", 0))
        total_dur    = float(wpm_block.get("speech_duration_s",
                         a.get("video_metadata", {}).get("duration_seconds", 60)))
        word_count   = int(wpm_block.get("total_words", 1))
        pause_data   = wpm_block.get("pauses", {})

        # Nested under fillers
        filler_block = a.get("fillers", {})
        filler_count = int(filler_block.get("total_fillers", 0))
        filler_rate  = float(filler_block.get("filler_ratio_%", 0))

        # Nested under pitch
        pitch_block  = a.get("pitch", {})
        pitch_mean   = float(pitch_block.get("pitch_mean_hz", 1))
        pitch_std    = float(pitch_block.get("pitch_std_hz", 0))
        pitch_var    = round((pitch_std / pitch_mean) * 100, 1) if pitch_mean > 0 else 0.0

        sub = {
         "speech_rate":    round(self._score_speech_rate(net_wpm),        1),
         "pause_quality":  round(self._score_pauses(pause_data, total_dur),1),
         "filler_control": round(self._score_fillers(filler_rate),         1),
         "pitch_variation":round(self._score_pitch_variation(pitch_var),   1),
        }

        w   = AUDIO_SUB_WEIGHTS
        dim = round(sum(sub[k] * w[k] for k in sub), 1)

        return {
            "sub_scores":      sub,
            "dimension_score": dim,
            "raw_metrics": {
            "net_wpm":             net_wpm,
            "gross_wpm":           float(wpm_block.get("gross_wpm", 0)),
            "filler_rate_pct":     filler_rate,
            "pitch_variation_pct": pitch_var,
            "pause_counts":        pause_data,
            "total_duration_s":    total_dur,
        },
    }

    # =========================================================================
    # NLP SUB-SCORES
    # =========================================================================

    def _score_vocabulary(self, root_ttr: float, lexical_density: float) -> float:
        """
        Root TTR (Guiraud's Index) = √(unique_lemmas) / total_tokens.
        Natural interview range: 4-9. Higher = richer, more varied vocabulary.

        Lexical density = content_words / total_words.
        Natural prose: 0.45-0.65. Too high sounds telegraphic; too low sounds filler-heavy.
        """
        ttr_score = self._pw(root_ttr, [
            (0.0, 20.0), (3.0, 45.0), (5.0, 65.0),
            (7.0, 88.0), (9.0, 100.0), (12.0, 100.0),
        ])
        ld_score = self._pw(lexical_density, [
            (0.0, 30.0), (0.30, 50.0), (0.45, 72.0),
            (0.60, 95.0), (0.72, 82.0), (0.85, 58.0),
        ])
        return round(0.6 * ttr_score + 0.4 * ld_score, 1)

    def compute_nlp_score(self) -> dict:
        n = self.nlp_data

    # Nested under grammar
        grammar_block   = n.get("grammar", {})
        grammar_score   = float(grammar_block.get("grammar_score", 0))
        grammar_errors  = int(grammar_block.get("total_errors", 0))

        # Nested under coherence
        coherence_block = n.get("coherence", {})
        coherence_score = float(coherence_block.get("coherence_score_100", 0))
        drift_count     = int(coherence_block.get("num_drift_points", 0))

    # Nested under vocabulary
        vocab_block  = n.get("vocabulary", {})
        root_ttr     = float(vocab_block.get("root_ttr", 0))
        lex_density  = float(vocab_block.get("lexical_density",
                         vocab_block.get("content_word_ratio", 0)))
        vocab_score  = self._score_vocabulary(root_ttr, lex_density)

    # Nested under ai_feedback
        ai_block = n.get("ai_feedback", {})
        ai_score = 0.0
        if isinstance(ai_block, dict):
        # Try common key names from Groq/Gemini responses
            ai_score = float(ai_block.get("communication_score", 0))


        ai_source = "api"
        if ai_score == 0:
            ai_score  = round(grammar_score * 0.5 + coherence_score * 0.5, 1)
            ai_source = "derived_grammar_coherence"

        sub = {
        "grammar":         round(grammar_score, 1),
        "vocabulary":      round(vocab_score,   1),
        "coherence":       round(coherence_score,1),
        "content_quality": round(ai_score,       1),
        }

        w   = NLP_SUB_WEIGHTS
        dim = round(sum(sub[k] * w[k] for k in sub), 1)

        return {
        "sub_scores":      sub,
        "dimension_score": dim,
        "raw_metrics": {
            "root_ttr":               root_ttr,
            "lexical_density":        lex_density,
            "grammar_errors":         grammar_errors,
            "coherence_drift_count":  drift_count,
            "content_quality_source": ai_source,
        },
    }

    # =========================================================================
    # VIDEO SUB-SCORES
    # =========================================================================

    def _score_blink_rate(self, blinks_per_min: float) -> float:
        """
        PROXY METRIC — not an emotional indicator. Labeled honestly.
        Normal human blink rate: 15-25/min (Doughty 2001, Ophthalmic Research).
        Low (<8): staring/glassy appearance.
        High (>35): possible physiological arousal.
        """
        return self._pw(blinks_per_min, [
            (0.0,  40.0), (8.0,  65.0), (15.0, 88.0),
            (22.0, 95.0), (30.0, 80.0), (40.0, 55.0), (55.0, 30.0),
        ])

    def _score_nod_rate(self, nods_per_min: float) -> float:
        """
        PROXY METRIC — not a confidence indicator. Labeled honestly.
        Natural acknowledgment nods: 2-6/min.
        Very frequent (>10/min): can appear mechanical or anxious.
        Zero nods: looks rigid.
        """
        return self._pw(nods_per_min, [
            (0.0, 60.0), (2.0, 80.0), (5.0, 95.0),
            (8.0, 82.0), (12.0, 65.0), (18.0, 40.0), (25.0, 25.0),
        ])

    def compute_video_score(self) -> dict:
        v = self.video_data

    # face_presence nested block
        fp_block  = v.get("face_presence", {})
        presence  = float(fp_block.get("presence_percentage", 0))

    # head_pose nested block
        hp_block        = v.get("head_pose", {})
        head_pose_score = float(hp_block.get("head_pose_score_100", 0))


    # gaze_estimation nested block
        gaze_block      = v.get("gaze_estimation", {})
        center_gaze_pct = float(gaze_block.get("center_gaze_pct",
                            gaze_block.get("center_percentage",
                            gaze_block.get("gaze_center_pct", 0))))

    # blink_detection nested block
        blink_block    = v.get("blink_detection", {})
        blinks_per_min = float(blink_block.get("blinks_per_minute",
                           blink_block.get("blinks_per_min", 0)))

    # facial_geometry nested block — expression stability
        fg_block    = v.get("facial_geometry", {})
        expr_stab = float(fg_block.get("expression_stability", 0))


    # head_nod nested block
        nod_block     = v.get("head_nod", {})
        nods_per_min = float(nod_block.get("nods_per_minute", 0))


        sub = {
        "face_presence":        round(min(presence, 100.0),              1),
        "head_pose":            round(head_pose_score,                   1),
        "gaze_direction":       round(min(center_gaze_pct, 100.0),       1),
        "blink_naturalness":    round(self._score_blink_rate(blinks_per_min), 1),
        "nod_naturalness":      round(self._score_nod_rate(nods_per_min),1),
        "expression_stability": round(expr_stab,                         1),
        }

        w   = VIDEO_SUB_WEIGHTS
        dim = round(sum(sub[k] * w[k] for k in sub), 1)

        return {
        "sub_scores":      sub,
        "dimension_score": dim,
        "raw_metrics": {
            "face_presence_pct": presence,
            "blinks_per_min":    blinks_per_min,
            "nods_per_min":      nods_per_min,
            "center_gaze_pct":   center_gaze_pct,
            "proxy_note": (
                "gaze_direction and blink_naturalness are proxy metrics, "
                "not emotional indicators."
            ),
        },
    }

    # =========================================================================
    # RULE-BASED FEEDBACK (no API calls — deterministic)
    # =========================================================================

    @staticmethod
    def _band(score: float) -> str:
        if score >= 85: return "Excellent"
        elif score >= 70: return "Good"
        elif score >= 55: return "Fair"
        elif score >= 40: return "Needs Improvement"
        return "Poor"

    def _generate_feedback(
        self, audio: dict, nlp: dict, video: dict, final: float
    ) -> dict:
        """
        Every strength/improvement is directly tied to a sub-score threshold.
        No randomness. No API. Runs offline.
        """
        a = audio["sub_scores"]
        n = nlp["sub_scores"]
        v = video["sub_scores"]

        strengths    = []
        improvements = []

        # ── Audio ─────────────────────────────────────────────────────────
        if a["speech_rate"] >= 75:
            strengths.append("Good speaking pace — easy to follow")
        elif a["speech_rate"] < 55:
            wpm = audio["raw_metrics"]["net_wpm"]
            tip = "Speak faster" if wpm < 110 else "Slow down"
            improvements.append(
                f"Speech rate off-target ({wpm:.0f} WPM). {tip} — "
                f"interview target is 120-160 WPM."
            )

        if a["filler_control"] >= 82:
            strengths.append("Minimal filler words — speech sounds confident")
        elif a["filler_control"] < 60:
            rate = audio["raw_metrics"]["filler_rate_pct"]
            improvements.append(
                f"High filler usage ({rate:.1f}% of words). "
                f"Replace fillers with a deliberate 1-second pause instead."
            )

        if a["pause_quality"] >= 75:
            strengths.append("Natural pause distribution — no awkward gaps")
        elif a["pause_quality"] < 52:
            improvements.append(
                "Too many long pauses (>2s detected). "
                "Briefly outline your answer mentally before speaking."
            )

        if a["pitch_variation"] >= 75:
            strengths.append("Expressive pitch variation — sounds engaged")
        elif a["pitch_variation"] < 50:
            improvements.append(
                "Flat pitch sounds monotone. Emphasise key words "
                "(numbers, outcomes) to naturally vary your tone."
            )

        # ── NLP ───────────────────────────────────────────────────────────
        if n["grammar"] >= 82:
            strengths.append("Clean grammar — projects professionalism")
        elif n["grammar"] < 60:
            errors = nlp["raw_metrics"]["grammar_errors"]
            improvements.append(
                f"{errors} grammar errors detected. "
                f"Review subject-verb agreement and tense consistency."
            )

        if n["vocabulary"] >= 75:
            strengths.append("Good vocabulary richness — avoids repetition")
        elif n["vocabulary"] < 50:
            improvements.append(
                "Limited vocabulary range. Incorporate domain-specific "
                "terminology and avoid reusing the same words."
            )

        if n["coherence"] >= 65:
            strengths.append("Answer stays on topic with logical flow")
        elif n["coherence"] < 45:
            drifts = nlp["raw_metrics"]["coherence_drift_count"]
            improvements.append(
                f"{drifts} topic transitions detected. "
                f"Use STAR (Situation-Task-Action-Result) to keep answers focused."
            )

        if n["content_quality"] >= 75:
            strengths.append("Strong content quality and answer depth")
        elif n["content_quality"] < 52:
            improvements.append(
                "Answer lacks depth or specific examples. "
                "Quantify achievements wherever possible (%, $, time saved)."
            )

        # ── Video ─────────────────────────────────────────────────────────
        if v["face_presence"] >= 92:
            strengths.append("Consistent camera presence throughout")
        elif v["face_presence"] < 70:
            improvements.append(
                "Frequent face drop-outs detected. Adjust camera height "
                "so your face is centred in frame at all times."
            )

        if v["head_pose"] >= 80:
            strengths.append("Good head orientation — attentive and forward-facing")
        elif v["head_pose"] < 55:
            improvements.append(
                "Excessive head movement or looking away. "
                "Treat the camera as the interviewer's eyes — stay forward-facing."
            )

        if v["blink_naturalness"] < 58:
            bpm = video["raw_metrics"]["blinks_per_min"]
            if bpm > 30:
                improvements.append(
                    f"Elevated blink rate ({bpm:.0f}/min) — "
                    f"more mock practice will reduce this naturally."
                )
            elif bpm < 8:
                improvements.append(
                    f"Very low blink rate ({bpm:.0f}/min) can look intense. "
                    f"Breathe normally and blink naturally."
                )

        if v["nod_naturalness"] < 58:
            nods = video["raw_metrics"]["nods_per_min"]
            if nods > 9:
                improvements.append(
                    f"Very frequent nodding ({nods:.0f}/min) looks mechanical. "
                    f"Reserve nods for genuine agreement — 2-6/min is natural."
                )

        if v["expression_stability"] >= 70:
            strengths.append("Consistent facial expression — composed under pressure")
        elif v["expression_stability"] < 42:
            improvements.append(
                "High expression variability. "
                "Aim for a calm baseline: slight smile, relaxed brow."
            )

        band = self._band(final)
        summaries = {
            "Excellent":         (f"Outstanding performance ({final:.1f}/100). "
                                  f"Communication is clear, confident, and structured. "
                                  f"Ready for senior-level interviews."),
            "Good":              (f"Strong performance ({final:.1f}/100). "
                                  f"Communication is effective with minor areas to refine."),
            "Fair":              (f"Adequate performance ({final:.1f}/100). "
                                  f"Several areas need consistent work before high-stakes interviews."),
            "Needs Improvement": (f"Below-average performance ({final:.1f}/100). "
                                  f"Focus on the top improvements listed and repeat practice."),
            "Poor":              (f"Significant communication gaps ({final:.1f}/100). "
                                  f"Foundational practice needed before interview readiness."),
        }

        return {
            "strengths":        strengths[:5],
            "improvements":     improvements[:5],
            "performance_band": band,
            "summary":          summaries[band],
        }

    # =========================================================================
    # DASHBOARD
    # =========================================================================

    def generate_dashboard(self, result: dict) -> str:
        ensure_dir(str(self.output_dir))

        fig = plt.figure(figsize=(18, 13))
        fig.patch.set_facecolor("#0d1117")

        gs = fig.add_gridspec(
            3, 3, hspace=0.45, wspace=0.35,
            left=0.06, right=0.97, top=0.93, bottom=0.04
        )
        ax_top      = fig.add_subplot(gs[0, :])
        ax_audio    = fig.add_subplot(gs[1, 0])
        ax_nlp      = fig.add_subplot(gs[1, 1])
        ax_video    = fig.add_subplot(gs[1, 2])
        ax_radar    = fig.add_subplot(gs[2, :2], polar=True)
        ax_feedback = fig.add_subplot(gs[2, 2])

        final = result["final_score"]
        band  = result["feedback"]["performance_band"]

        # ── Row 1: final score ────────────────────────────────────────────
        ax_top.set_facecolor("#161b22")
        bar_color = "#2ea44f" if final >= 70 else "#e3b341" if final >= 50 else "#f85149"
        ax_top.barh([""], [100],   color="#21262d", height=0.55, zorder=0)
        ax_top.barh([""], [final], color=bar_color, height=0.55, zorder=1)
        ax_top.set_xlim(0, 115)
        ax_top.set_title(
            f"Final Communication Score:  {final}/100   ·   {band}",
            color="white", fontsize=15, fontweight="bold", pad=8,
        )
        ax_top.text(final + 1, 0, f"{final:.1f}", va="center",
                    color="white", fontsize=13, fontweight="bold")
        for sp in ax_top.spines.values():
            sp.set_visible(False)
        ax_top.tick_params(colors="white")

        # Dimension chips
        dims = {
            "Audio": (result["audio"]["dimension_score"], "#58a6ff"),
            "NLP":   (result["nlp"]["dimension_score"],   "#bc8cff"),
            "Video": (result["video"]["dimension_score"], "#3fb950"),
        }
        chip_x = [76, 87, 98]
        for (label, (score, col)), x in zip(dims.items(), chip_x):
            ax_top.text(
                x, 0, f"{label}: {score:.0f}",
                va="center", ha="center", color=col, fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#21262d",
                          edgecolor=col, linewidth=1.2),
            )

        # ── Row 2: sub-score bars ─────────────────────────────────────────
        def _sub_bar(ax, sub_scores, title, accent):
            ax.set_facecolor("#161b22")
            labels = [k.replace("_", " ").title() for k in sub_scores]
            values = list(sub_scores.values())
            colors = [accent if v >= 70 else "#e3b341" if v >= 50 else "#f85149"
                      for v in values]
            bars = ax.barh(labels, values, color=colors, height=0.55)
            ax.set_xlim(0, 115)
            ax.set_title(title, color="white", fontsize=11, fontweight="bold")
            ax.tick_params(colors="#8b949e", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#30363d")
            for bar, val in zip(bars, values):
                ax.text(
                    min(val + 1.5, 108),
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.0f}", va="center", color="white", fontsize=8,
                )

        _sub_bar(ax_audio, result["audio"]["sub_scores"],
                 f"Audio  [{result['audio']['dimension_score']:.0f}/100]", "#58a6ff")
        _sub_bar(ax_nlp, result["nlp"]["sub_scores"],
                 f"Language  [{result['nlp']['dimension_score']:.0f}/100]", "#bc8cff")
        _sub_bar(ax_video, result["video"]["sub_scores"],
                 f"Video  [{result['video']['dimension_score']:.0f}/100]", "#3fb950")

        # ── Row 3a: radar chart ───────────────────────────────────────────
        cats = ["Speech\nRate", "Filler\nControl", "Grammar",
                "Vocab", "Coherence", "Head\nPose", "Expression\nStability"]
        vals = [
            result["audio"]["sub_scores"]["speech_rate"],
            result["audio"]["sub_scores"]["filler_control"],
            result["nlp"]["sub_scores"]["grammar"],
            result["nlp"]["sub_scores"]["vocabulary"],
            result["nlp"]["sub_scores"]["coherence"],
            result["video"]["sub_scores"]["head_pose"],
            result["video"]["sub_scores"]["expression_stability"],
        ]
        N      = len(cats)
        angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]
        rvals  = vals + [vals[0]]

        ax_radar.set_facecolor("#161b22")
        ax_radar.plot(angles, rvals, "o-", lw=2, color="#58a6ff")
        ax_radar.fill(angles, rvals, alpha=0.20, color="#58a6ff")
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(cats, color="#c9d1d9", size=8)
        ax_radar.set_ylim(0, 100)
        ax_radar.set_yticks([20, 40, 60, 80, 100])
        ax_radar.set_yticklabels(["20", "40", "60", "80", "100"],
                                  color="#8b949e", size=7)
        ax_radar.set_title("Skill Radar", color="white", size=11,
                            fontweight="bold", pad=20)
        ax_radar.spines["polar"].set_color("#30363d")
        ax_radar.grid(color="#30363d", linewidth=0.8)

        # ── Row 3b: feedback panel ────────────────────────────────────────
        ax_feedback.set_facecolor("#161b22")
        ax_feedback.axis("off")
        ax_feedback.set_title("Key Feedback", color="white",
                               fontsize=11, fontweight="bold")

        fb = result["feedback"]
        y  = 0.97
        dy = 0.115

        ax_feedback.text(0.03, y, "✓  Strengths", color="#3fb950",
                         fontsize=9, fontweight="bold",
                         transform=ax_feedback.transAxes)
        y -= dy * 0.7
        for s in fb["strengths"][:3]:
            txt = (s[:50] + "…") if len(s) > 50 else s
            ax_feedback.text(0.03, y, f"• {txt}", color="#8b949e", fontsize=8,
                             transform=ax_feedback.transAxes)
            y -= dy

        y -= dy * 0.3
        ax_feedback.text(0.03, y, "⚠  Improvements", color="#e3b341",
                         fontsize=9, fontweight="bold",
                         transform=ax_feedback.transAxes)
        y -= dy * 0.7
        for imp in fb["improvements"][:3]:
            txt = (imp[:50] + "…") if len(imp) > 50 else imp
            ax_feedback.text(0.03, y, f"• {txt}", color="#8b949e", fontsize=8,
                             transform=ax_feedback.transAxes)
            y -= dy

        ax_feedback.text(
            0.03, 0.04, fb["summary"][:120],
            color="#58a6ff", fontsize=7.5, fontstyle="italic",
            transform=ax_feedback.transAxes,
        )

        plt.suptitle(
            f"AI Interview Analyzer — Communication Assessment  "
            f"[{self.question_id}]  ·  {result.get('timestamp', '')}",
            color="#c9d1d9", fontsize=12, y=0.99,
        )

        out_path = self.output_dir / f"final_score_{self.question_id}.png"
        plt.savefig(str(out_path), bbox_inches="tight",
                    facecolor=fig.get_facecolor(), dpi=110)
        plt.close(fig)
        self.logger.info(f"Dashboard saved → {out_path}")
        return str(out_path)

    # =========================================================================
    # SAVE + RUN
    # =========================================================================

    def save_results(self, result: dict) -> str:
        ensure_dir(str(self.output_dir))
        out = self.output_dir / f"final_score_{self.question_id}.json"
        save_json(result, str(out))
        self.logger.info(f"Scores saved → {out}")
        return str(out)

    def run(self) -> dict:
        """
        Full pipeline:
          1. Load JSONs  →  2. Compute dimension scores  →  3. Weighted final
          →  4. Rule-based feedback  →  5. Save JSON + PNG  →  6. Return result
        """
        self.load_results()

        audio_r = self.compute_audio_score()
        nlp_r   = self.compute_nlp_score()
        video_r = self.compute_video_score()

        w     = SCORING_WEIGHTS
        final = round(
            audio_r["dimension_score"] * w["audio"] +
            nlp_r["dimension_score"]   * w["nlp"]   +
            video_r["dimension_score"] * w["video"],
            1,
        )

        feedback = self._generate_feedback(audio_r, nlp_r, video_r, final)

        result = {
            "question_id":  self.question_id,
            "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "final_score":  final,
            "audio":        audio_r,
            "nlp":          nlp_r,
            "video":        video_r,
            "feedback":     feedback,
            "weights_used": w,
        }

        self.save_results(result)
        self.generate_dashboard(result)

        sep = "=" * 54
        self.logger.info(sep)
        self.logger.info(f"  FINAL SCORE    : {final}/100  ({feedback['performance_band']})")
        self.logger.info(f"  Audio (×{w['audio']:.2f})  : {audio_r['dimension_score']}/100")
        self.logger.info(f"  NLP   (×{w['nlp']:.2f})  : {nlp_r['dimension_score']}/100")
        self.logger.info(f"  Video (×{w['video']:.2f})  : {video_r['dimension_score']}/100")
        if feedback["improvements"]:
            self.logger.info(f"  Top gap        : {feedback['improvements'][0]}")
        self.logger.info(sep)

        return result


# ============================================================================
# SESSION AGGREGATOR
# ============================================================================

class SessionAggregator:
    """
    Aggregates multiple ScoringEngine.run() outputs into one session report.

    NOT a blind average. Applies:
      ① Consistency penalty  (std_dev × 0.15, capped at 5 pts)
      ② Trend analysis       (first-half vs second-half avg, needs ≥4 answers)
      ③ Ranking              (best / worst answer by final_score)
      ④ Weakest dimension    (which of audio/nlp/video needs the most work)
    """

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir or OUTPUT_DIRS["final"])
        self.logger     = get_logger("session_aggregator")

    @staticmethod
    def _band(s: float) -> str:
        if s >= 85: return "Excellent"
        elif s >= 70: return "Good"
        elif s >= 55: return "Fair"
        elif s >= 40: return "Needs Improvement"
        return "Poor"

    def aggregate(self, question_scores: list) -> dict:
        """
        Args:
            question_scores: list of dicts, each from ScoringEngine.run()
        Returns:
            session_report dict (saved to output/final/session_report.json)
        """
        if not question_scores:
            raise ValueError("No question scores to aggregate.")

        n      = len(question_scores)
        finals = [q["final_score"] for q in question_scores]
        a_dims = [q["audio"]["dimension_score"] for q in question_scores]
        n_dims = [q["nlp"]["dimension_score"]   for q in question_scores]
        v_dims = [q["video"]["dimension_score"] for q in question_scores]

        mean_score = float(np.mean(finals))
        std_score  = float(np.std(finals))

        # ① Consistency penalty
        # Rationale: 80→40→80 = not interview-ready as 65→65→65.
        # Penalty is small (max 5pts) so it doesn't dominate the score.
        c_penalty     = round(min(std_score * 0.15, 5.0), 2)
        session_score = round(mean_score - c_penalty, 1)

        # ② Trend analysis (requires ≥4 answers for signal)
        trend       = "insufficient_data"
        trend_delta = 0.0
        if n >= 4:
            mid         = n // 2
            delta       = float(np.mean(finals[mid:])) - float(np.mean(finals[:mid]))
            trend_delta = round(delta, 1)
            trend       = "improving" if delta > 3 else "declining" if delta < -3 else "consistent"

        # Consistency label
        c_label = (
            "Very Consistent" if std_score < 5 else
            "Consistent"      if std_score < 10 else
            "Somewhat Variable" if std_score < 15 else
            "Highly Variable"
        )

        # ③ Dimension averages + weakest
        dim_avgs = {
            "audio": round(float(np.mean(a_dims)), 1),
            "nlp":   round(float(np.mean(n_dims)), 1),
            "video": round(float(np.mean(v_dims)), 1),
        }
        weakest = min(dim_avgs, key=dim_avgs.get)
        dim_labels = {
            "audio": "Verbal Delivery",
            "nlp":   "Language & Content",
            "video": "Non-Verbal Communication",
        }

        # ④ Ranking
        ranked = sorted(
            [(q["question_id"], q["final_score"]) for q in question_scores],
            key=lambda x: x[1], reverse=True,
        )

        report = {
            "session_timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_questions":      n,
            "session_score":        session_score,
            "performance_band":     self._band(session_score),
            "mean_score":           round(mean_score, 1),
            "score_std_dev":        round(std_score, 1),
            "consistency_penalty":  c_penalty,
            "consistency_label":    c_label,
            "trend":                trend,
            "trend_delta":          trend_delta,
            "dimension_averages":   dim_avgs,
            "weakest_dimension":    f"{weakest}  ({dim_labels[weakest]})",
            "answer_ranking":       [
                {"rank": i + 1, "question_id": qid, "score": sc}
                for i, (qid, sc) in enumerate(ranked)
            ],
            "best_answer_id":       ranked[0][0] if ranked else None,
            "worst_answer_id":      ranked[-1][0] if ranked else None,
            "per_question_scores":  [
                {"question_id": q["question_id"], "final_score": q["final_score"]}
                for q in question_scores
            ],
        }

        ensure_dir(str(self.output_dir))
        out = self.output_dir / "session_report.json"
        save_json(report, str(out))
        self.logger.info(
            f"Session report → {out} | "
            f"Score: {session_score}/100 | Trend: {trend} | {c_label}"
        )
        return report


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 4 — Scoring Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--audio",       default="output/audio/audio_results.json")
    parser.add_argument("--nlp",         default="output/nlp/nlp_results.json")
    parser.add_argument("--video",       default="output/video/video_results.json")
    parser.add_argument("--output",      default=None)
    parser.add_argument("--question-id", default="Q1")
    args = parser.parse_args()

    engine = ScoringEngine(
        audio_results_path=args.audio,
        nlp_results_path=args.nlp,
        video_results_path=args.video,
        output_dir=args.output,
        question_id=args.question_id,
    )
    r = engine.run()

    print(f"\n{'='*54}")
    print(f"  FINAL SCORE : {r['final_score']}/100  ({r['feedback']['performance_band']})")
    print(f"  Audio       : {r['audio']['dimension_score']}/100")
    print(f"  NLP         : {r['nlp']['dimension_score']}/100")
    print(f"  Video       : {r['video']['dimension_score']}/100")
    print(f"{'='*54}")
    print("\n  Strengths:")
    for s in r["feedback"]["strengths"]:
        print(f"    ✓  {s}")
    print("\n  Improvements:")
    for imp in r["feedback"]["improvements"]:
        print(f"    ⚠  {imp}")
    print()