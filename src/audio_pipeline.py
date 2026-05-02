from pathlib import Path
"""
src/audio_pipeline.py
─────────────────────
Phase 1: Audio Analysis Pipeline

Architecture: Class-based (AudioPipeline)
    Why a class, not plain functions?
    - State management: Whisper result, WPM data, pitch data etc. are computed
      once and reused by multiple methods. A class holds them as attributes
      rather than passing large dicts between every function call.
    - Clear execution contract: run() is the single entry point. Downstream
      code (scoring_engine, main.py) calls one method and gets results.
    - Testable: Each module (method) can be tested in isolation.

Modules (in execution order):
    1. extract_audio             → FFmpeg: MP4 → 16kHz mono WAV
    2. transcribe                → Whisper small: WAV → text + word timestamps
    3. analyze_wpm_and_pauses    → Gross WPM, Net WPM, 3-tier pause classification
    4. detect_fillers            → Regex filler word detection on transcript
    5. detect_nonlexical_fillers → Audio energy + ZCR in pause windows
    6. analyze_pitch             → librosa pyin: f0 extraction + variation score
    7. generate_dashboard        → 2×2 matplotlib chart
    8. save_results              → Structured JSON output

Entry point (CLI):
    python src/audio_pipeline.py --video assets/sample_interview5.mp4

Entry point (from other modules):
    from src.audio_pipeline import AudioPipeline
    pipeline = AudioPipeline(video_path="...", output_dir="output/audio")
    results  = pipeline.run()
"""

import os
import re
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — prevents GUI popups in server mode
import matplotlib.pyplot as plt
import whisper

# ── Internal imports ──────────────────────────────────────────────────────────
# Insert project root into sys.path so imports work whether you run this file
# directly (python src/audio_pipeline.py) or import it (from src.audio_pipeline).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.settings import (
    WHISPER_MODEL_SIZE,
    AUDIO_SAMPLE_RATE,
    PAUSE_THRESHOLDS,
    FILLER_WORDS,
    NONLEXICAL_ENERGY_THRESHOLD,
    NONLEXICAL_ZCR_THRESHOLD,
    NONLEXICAL_PAUSE_MARGIN_SEC,
    NONLEXICAL_MIN_PAUSE_SEC,
    PITCH_FMIN_NOTE,
    PITCH_FMAX_NOTE,
    PITCH_FRAME_LENGTH,
    PITCH_VARIATION_MONOTONE,
    PITCH_VARIATION_MODERATE,
    WPM_TOO_SLOW,
    WPM_IDEAL_LOW,
    WPM_IDEAL_HIGH,
    LOGS_DIR,
)
from src.utils.logger import get_logger
from src.utils.file_utils import (
    ensure_dir,
    save_json,
    assert_file_exists,
    get_file_size_kb,
)


class AudioPipeline:
    """
    End-to-end audio analysis for interview communication assessment.

    Instantiate with paths, call run() to execute full pipeline.

    Attributes (populated after run()):
        _whisper_result   : Raw Whisper output dict
        _wpm_pause_data   : WPM metrics + pause list
        _filler_data      : Lexical filler counts
        _nonlexical_data  : Audio-level filler detection results
        _pitch_data       : Pitch statistics (includes raw arrays for chart)
    """

    def __init__(self, video_path: str, output_dir: str):
        """
        Parameters:
            video_path : Absolute or relative path to input video file.
            output_dir : Directory where audio outputs will be saved.
                         Created automatically if it doesn't exist.
        """
        self.video_path   = video_path
        self.output_dir   = ensure_dir(output_dir)
        self.audio_path   = os.path.join(output_dir, "extracted_audio.wav")
        self.results_path = os.path.join(output_dir, "audio_results.json")
        self.chart_path   = os.path.join(output_dir, "audio_dashboard.png")

        self.logger = get_logger("AudioPipeline", log_dir=LOGS_DIR)

        # Internal state — None until corresponding module runs
        self._whisper_result  = None
        self._wpm_pause_data  = None
        self._filler_data     = None
        self._nonlexical_data = None
        self._pitch_data      = None

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 1: Audio Extraction
    # ──────────────────────────────────────────────────────────────────────────

    def extract_audio(self) -> str:
        """
        Extract 16kHz mono WAV audio from video using FFmpeg.

        Why 16kHz?
            Whisper's mel spectrogram is computed at 16,000 Hz internally.
            Providing audio at this exact rate avoids a resampling step,
            saving ~1–2 seconds per video and preserving signal fidelity.

        Why mono?
            Speech is identical in both stereo channels for a single speaker.
            Mono halves the data volume with zero accuracy loss for Whisper.

        FFmpeg flags:
            -vn            : Skip video track (audio-only extraction)
            -acodec pcm_s16le : 16-bit signed PCM — the standard uncompressed WAV format
            -ar 16000      : Sample rate = 16,000 Hz
            -ac 1          : 1 audio channel (mono)
            -y             : Overwrite output file without prompting

        Returns:
            Path to the extracted WAV file.

        Raises:
            FileNotFoundError : If video_path does not exist.
            RuntimeError      : If FFmpeg exits with non-zero return code.
        """
        assert_file_exists(self.video_path, "Video")

        video_abs = str(Path(self.video_path).resolve())
        audio_abs = str(Path(self.audio_path).resolve())
        command = [
            "ffmpeg",
            "-i",       video_abs,
            "-vn",
            "-acodec",  "pcm_s16le",
            "-ar",      str(AUDIO_SAMPLE_RATE),
            "-ac",      "1",
            "-y",
            audio_abs,
        ]

        self.logger.info("Extracting audio from video...")
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        if result.returncode != 0:
            error = result.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"FFmpeg failed:\n{error}")

        size_kb = get_file_size_kb(self.audio_path)
        self.logger.info(f"Audio extracted → {self.audio_path}  ({size_kb:.1f} KB)")
        return self.audio_path

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 2: Transcription
    # ──────────────────────────────────────────────────────────────────────────

    def transcribe(self) -> dict:
        """
        Transcribe audio using OpenAI Whisper (small model).

        Model choice rationale (see config/settings.py WHISPER_MODEL_SIZE):
            'small' is the maximum reliable model for a 4GB VRAM GPU.
            Accuracy on Indian-accented English technical speech: ~88–89%.

        word_timestamps=True:
            Returns start and end time for every word in the transcript.
            This is not optional — pause detection and WPM both depend on it.
            Without word timestamps, we cannot tell when words were spoken.

        language="en":
            Forces English decoding. Without this, Whisper runs language
            detection on the first 30 seconds, wasting ~2–3 seconds per run.

        Returns:
            Whisper result dict containing:
                result["text"]     : Full transcript as string
                result["segments"] : List of segment dicts, each containing
                                     "words" list with per-word timestamps

        Raises:
            FileNotFoundError : If audio_path does not exist.
            RuntimeError      : If transcription returns no segments.
        """
        assert_file_exists(self.audio_path, "Audio file")

        self.logger.info(f"Loading Whisper '{WHISPER_MODEL_SIZE}' model...")
        self.logger.info("First run downloads ~461 MB. Subsequent runs use cache.")

        model = whisper.load_model(WHISPER_MODEL_SIZE)
        self.logger.info("Model loaded. Transcribing...")

        result = model.transcribe(
            self.audio_path,
            language="en",
            word_timestamps=True,
            verbose=False
        )

        if not result.get("segments"):
            raise RuntimeError(
                "Whisper returned no segments. "
                "Check audio quality or try a different video."
            )

        word_count = len(result["text"].split())
        self.logger.info(f"Transcription complete — {word_count} words detected")

        self._whisper_result = result
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 3: WPM + Pause Detection
    # ──────────────────────────────────────────────────────────────────────────

    def analyze_wpm_and_pauses(self) -> dict:
        """
        Compute Gross WPM, Net WPM, and classify pauses by duration tier.

        Gross WPM = total_words / total_speech_duration_minutes
            Represents what the listener experiences — how fast speech feels.
            Slow Gross WPM feels dragging even if articulation is fast.

        Net WPM = total_words / (total_duration - pause_time)_minutes
            Represents actual articulation speed — how fast words are spoken.

        Why both matter:
            High Net WPM + Low Gross WPM = fast talker who pauses constantly.
            This candidate sounds hesitant even though they articulate quickly.
            Reporting only one metric would give incomplete — or wrong — feedback.

        Pause detection:
            Gap = words[i].start - words[i-1].end
            Any gap >= 0.3s is classified into a tier (see PAUSE_THRESHOLDS).

        Returns:
            Dict with WPM values, classified pause list, pause counts.

        Raises:
            RuntimeError : If transcribe() has not been called first.
        """
        if self._whisper_result is None:
            raise RuntimeError(
                "transcribe() must be called before analyze_wpm_and_pauses()"
            )

        # ── Extract all words with timestamps ─────────────────────────────────
        words = []
        for segment in self._whisper_result["segments"]:
            if "words" not in segment:
                continue
            for w in segment["words"]:
                word_text = w["word"].strip()
                if word_text:
                    words.append({
                        "word":  word_text,
                        "start": round(w["start"], 3),
                        "end":   round(w["end"],   3)
                    })

        if len(words) < 2:
            self.logger.warning(
                "Fewer than 2 word timestamps found. "
                "Transcription may have failed or audio is very short."
            )
            return {}

        total_words        = len(words)
        speech_start       = words[0]["start"]
        speech_end         = words[-1]["end"]
        total_duration_sec = speech_end - speech_start

        # ── Detect and classify pauses ────────────────────────────────────────
        pauses           = []
        total_pause_time = 0.0

        short_lo  = PAUSE_THRESHOLDS["short"][0]
        medium_lo = PAUSE_THRESHOLDS["medium"][0]
        long_lo   = PAUSE_THRESHOLDS["long"][0]

        for i in range(1, len(words)):
            gap = round(words[i]["start"] - words[i - 1]["end"], 3)

            if gap >= short_lo:
                if   gap < medium_lo: tier = "short"
                elif gap < long_lo:   tier = "medium"
                else:                 tier = "long"

                pauses.append({
                    "after_word":  words[i - 1]["word"],
                    "before_word": words[i]["word"],
                    "gap_seconds": gap,
                    "tier":        tier,
                    "timestamp":   words[i - 1]["end"]
                })
                total_pause_time += gap

        # ── Compute WPM ───────────────────────────────────────────────────────
        net_speaking_time  = total_duration_sec - total_pause_time
        duration_min_gross = total_duration_sec / 60.0
        duration_min_net   = net_speaking_time  / 60.0

        gross_wpm = round(total_words / duration_min_gross, 1) if duration_min_gross > 0 else 0
        net_wpm   = round(total_words / duration_min_net,   1) if duration_min_net   > 0 else 0

        # ── Count pauses by tier ──────────────────────────────────────────────
        pause_counts = {"short": 0, "medium": 0, "long": 0}
        for p in pauses:
            pause_counts[p["tier"]] += 1

        self._wpm_pause_data = {
            "total_words":               total_words,
            "speech_duration_seconds":   round(total_duration_sec, 2),
            "total_pause_time_seconds":  round(total_pause_time, 2),
            "net_speaking_time_seconds": round(net_speaking_time, 2),
            "gross_wpm":                 gross_wpm,
            "net_wpm":                   net_wpm,
            "pauses":                    pauses,
            "pause_counts":              pause_counts,
            "words":                     words      # retained in memory, not saved to JSON
        }

        self.logger.info(
            f"WPM — Gross: {gross_wpm}  |  Net: {net_wpm}  |  "
            f"Pauses: {pause_counts}"
        )
        return self._wpm_pause_data

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 4: Lexical Filler Detection
    # ──────────────────────────────────────────────────────────────────────────

    def detect_fillers(self) -> dict:
        """
        Detect filler words in transcript using regex with word boundaries.

        Design note — word boundary matching:
            Pattern: r'\\b' + re.escape(filler) + r'\\b'
            This ensures "like" does not match inside "likewise" or "dislike".
            Without \\b, we would get false matches on substrings.

        Design note — removed high-false-positive words:
            "so", "right", "okay", "well" removed from FILLER_WORDS.
            These are legitimate discourse markers in technical explanation.
            See config/settings.py for full rationale and tracking note.

        Filler ratio:
            total_fillers / total_words × 100
            < 5%  → acceptable
            5–10% → high — noticeable and distracting
            > 10% → very high — significant verbal tic, must address

        Returns:
            Dict with per-filler counts, total, and ratio as percentage.

        Raises:
            RuntimeError : If transcribe() has not been called first.
        """
        if self._whisper_result is None:
            raise RuntimeError(
                "transcribe() must be called before detect_fillers()"
            )

        transcript    = self._whisper_result["text"].lower()
        filler_counts = {}
        total_fillers = 0

        for filler in FILLER_WORDS:
            pattern = r'\b' + re.escape(filler) + r'\b'
            matches = re.findall(pattern, transcript)
            count   = len(matches)
            if count > 0:
                filler_counts[filler] = count
                total_fillers        += count

        # Sort descending by frequency for dashboard display
        filler_counts = dict(
            sorted(filler_counts.items(), key=lambda x: x[1], reverse=True)
        )

        total_words  = len(transcript.split())
        filler_ratio = (total_fillers / total_words * 100) if total_words > 0 else 0.0

        self._filler_data = {
            "filler_counts":  filler_counts,
            "total_fillers":  total_fillers,
            "filler_ratio_%": round(filler_ratio, 2)
        }

        self.logger.info(
            f"Fillers — {total_fillers} detected  "
            f"({filler_ratio:.1f}% of {total_words} words)"
        )
        return self._filler_data

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 5: Non-Lexical Filler Detection
    # ──────────────────────────────────────────────────────────────────────────

    def detect_nonlexical_fillers(self) -> dict:
        """
        Detect voiced fillers (uh, um, ah, hmm) in pause windows via audio signal.

        Problem this solves:
            Whisper often drops or mishears short non-lexical sounds.
            "Uh" might be transcribed as nothing, or as "a", or as silence.
            We catch these by analyzing the raw audio signal during pauses.

        Method (per pause window):
            1. Extract audio slice for the pause duration
            2. Apply 50ms margin on each side (avoids word boundary artifacts)
            3. Compute RMS energy → is there ANY sound in this window?
            4. Compute Zero Crossing Rate (ZCR) → is it voiced or noise?
            5. voiced = (energy > threshold) AND (zcr < threshold)

        ZCR intuition:
            Imagine tracing a waveform. "Uh" sounds like a smooth hill — it
            crosses zero slowly (low ZCR). White noise looks like a jagged
            mountain range — it crosses zero constantly (high ZCR).

        Honest limitation:
            This is a heuristic classifier, not a trained model.
            Thresholds in config/settings.py were calibrated on clean audio.
            In noisy recording environments, accuracy degrades.

        Returns:
            Dict with detected filler list, total count, and calibration data.

        Raises:
            RuntimeError : If analyze_wpm_and_pauses() has not been called first.
        """
        if self._wpm_pause_data is None:
            raise RuntimeError(
                "analyze_wpm_and_pauses() must be called before "
                "detect_nonlexical_fillers()"
            )

        self.logger.info("Loading audio for non-lexical filler analysis...")
        y, sr         = librosa.load(self.audio_path, sr=AUDIO_SAMPLE_RATE)
        total_samples = len(y)
        pause_list    = self._wpm_pause_data["pauses"]

        nonlexical_fillers = []
        analyzed_pauses    = []

        for pause in pause_list:
            start_sec = pause["timestamp"]
            end_sec   = start_sec + pause["gap_seconds"]

            # Apply margin — prevents bleeding from adjacent word audio
            start_sec += NONLEXICAL_PAUSE_MARGIN_SEC
            end_sec   -= NONLEXICAL_PAUSE_MARGIN_SEC

            # Skip if pause is too short after margin removal
            if (end_sec - start_sec) < NONLEXICAL_MIN_PAUSE_SEC:
                continue

            # Convert time → sample indices, clamped to audio bounds
            start_sample = max(0, min(int(start_sec * sr), total_samples - 1))
            end_sample   = max(0, min(int(end_sec   * sr), total_samples))

            if start_sample >= end_sample:
                continue

            slice_audio = y[start_sample:end_sample]
            if len(slice_audio) < 10:
                continue

            # ── RMS Energy ────────────────────────────────────────────────────
            rms_energy = float(np.sqrt(np.mean(slice_audio ** 2)))

            # ── Zero Crossing Rate ────────────────────────────────────────────
            zcr = float(np.mean(
                librosa.feature.zero_crossing_rate(
                    slice_audio,
                    frame_length=512,
                    hop_length=128
                )
            ))

            # ── Classification ────────────────────────────────────────────────
            is_voiced = (
                rms_energy > NONLEXICAL_ENERGY_THRESHOLD and
                zcr        < NONLEXICAL_ZCR_THRESHOLD
            )

            entry = {
                "timestamp":  round(start_sec, 2),
                "duration_s": round(pause["gap_seconds"], 2),
                "after_word": pause["after_word"],
                "rms_energy": round(rms_energy, 5),
                "zcr":        round(zcr, 4),
                "is_filler":  is_voiced,
                "tier":       pause["tier"]
            }
            analyzed_pauses.append(entry)

            if is_voiced:
                nonlexical_fillers.append(entry)

        self._nonlexical_data = {
            "nonlexical_fillers":    nonlexical_fillers,
            "total_nonlexical":      len(nonlexical_fillers),
            "total_pauses_analyzed": len(analyzed_pauses),
            "thresholds_used": {
                "energy_threshold": NONLEXICAL_ENERGY_THRESHOLD,
                "zcr_threshold":    NONLEXICAL_ZCR_THRESHOLD
            }
            # Note: full analyzed_pauses list not saved — too verbose for JSON.
            # Available in-memory via pipeline._nonlexical_data for debugging.
        }

        self.logger.info(
            f"Non-lexical fillers — {len(nonlexical_fillers)} detected "
            f"from {len(analyzed_pauses)} pauses analyzed"
        )
        return self._nonlexical_data

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 6: Pitch Variation Analysis
    # ──────────────────────────────────────────────────────────────────────────

    def analyze_pitch(self) -> dict:
        """
        Extract fundamental frequency (f0) over time and compute variation score.

        Algorithm: librosa pyin (probabilistic YIN)
            pyin returns f0 estimates AND a voiced_flag boolean array.
            voiced_flag[i] = True only where speech is confidently detected.
            We analyze ONLY voiced frames → excludes silence/noise from stats.

        Why pyin over older yin algorithm?
            yin returns wrong pitch estimates during silence (guesses a frequency).
            pyin returns NaN during unvoiced frames → we filter with voiced_flag.
            This makes mean/std reliable — no silence is contaminating the stats.

        Variation score = (std_dev / mean) × 100  [coefficient of variation]
            Interprets as: "What % of the mean does the pitch deviate by?"
            Thresholds (configured in settings.py):
                < 10% → Monotone — robotic, disengaging delivery
                10–20% → Moderate — acceptable, room to improve
                > 20% → Expressive — confident and engaging

        Returns:
            Dict with pitch statistics. Raw numpy arrays stored with "_" prefix
            for dashboard use only — stripped before JSON serialization.

        Raises:
            FileNotFoundError : If audio_path does not exist.
        """
        assert_file_exists(self.audio_path, "Audio file")

        self.logger.info("Analyzing pitch with pyin (this takes ~10–20 seconds)...")
        y, sr = librosa.load(self.audio_path, sr=AUDIO_SAMPLE_RATE)

        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz(PITCH_FMIN_NOTE),
            fmax=librosa.note_to_hz(PITCH_FMAX_NOTE),
            sr=sr,
            frame_length=PITCH_FRAME_LENGTH
        )

        # Filter to only voiced frames
        voiced_f0 = f0[voiced_flag]

        if len(voiced_f0) == 0:
            self.logger.warning(
                "No voiced frames detected. Check audio quality or microphone input."
            )
            return {}

        pitch_mean      = float(np.nanmean(voiced_f0))
        pitch_std       = float(np.nanstd(voiced_f0))
        pitch_min       = float(np.nanmin(voiced_f0))
        pitch_max       = float(np.nanmax(voiced_f0))
        variation_score = (pitch_std / pitch_mean * 100) if pitch_mean > 0 else 0.0

        self._pitch_data = {
            # ── JSON-serializable fields (saved to disk) ──────────────────────
            "pitch_mean_hz":     round(pitch_mean, 2),
            "pitch_std_hz":      round(pitch_std,  2),
            "pitch_min_hz":      round(pitch_min,  2),
            "pitch_max_hz":      round(pitch_max,  2),
            "variation_score_%": round(variation_score, 2),
            "duration_seconds":  round(len(y) / sr, 2),
            # ── Internal fields (chart only — prefix "_" = not saved to JSON) ─
            "_f0":          f0,
            "_voiced_flag": voiced_flag,
            "_sr":          sr
        }

        self.logger.info(
            f"Pitch — mean: {pitch_mean:.1f} Hz  |  "
            f"std: {pitch_std:.1f} Hz  |  "
            f"variation: {variation_score:.1f}%"
        )
        return self._pitch_data

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 7: Dashboard Generation
    # ──────────────────────────────────────────────────────────────────────────

    def generate_dashboard(self) -> str:
        """
        Generate and save a 2×2 summary dashboard image.

        Panels:
            [0,0] Top-left  : Pitch (f0) over time — shows monotone vs expressive
            [0,1] Top-right : Pause count by tier — shows hesitation pattern
            [1,0] Bot-left  : Top filler word frequency — shows verbal tics
            [1,1] Bot-right : Key metrics table — WPM, fillers, pitch, pauses

        matplotlib.use("Agg"):
            Set at module import. Forces non-interactive backend.
            Without this, plt.savefig() in a server/API context opens a GUI
            window (or crashes on headless systems). Agg renders to memory only.

        plt.close(fig):
            Critical — always close after saving.
            matplotlib keeps figures in memory until closed.
            Running 10 videos without close() = 10 figures accumulated in RAM.

        Returns:
            Path to saved dashboard PNG.

        Raises:
            RuntimeError : If upstream modules haven't run yet.
        """
        if any(d is None for d in [
            self._wpm_pause_data,
            self._filler_data,
            self._pitch_data
        ]):
            raise RuntimeError(
                "generate_dashboard() requires: analyze_wpm_and_pauses(), "
                "detect_fillers(), and analyze_pitch() to have run first."
            )

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle(
            "Audio Analysis Dashboard — Phase 1",
            fontsize=14, fontweight="bold"
        )

        # ── Panel [0,0]: Pitch over time ──────────────────────────────────────
        ax1   = axes[0, 0]
        f0    = self._pitch_data["_f0"]
        sr    = self._pitch_data["_sr"]
        times = librosa.times_like(f0, sr=sr)
        ax1.plot(times, f0, color="#5B6FA6", linewidth=0.8, alpha=0.9)
        ax1.set_title("Pitch (f0) Over Time")
        ax1.set_xlabel("Time (seconds)")
        ax1.set_ylabel("Frequency (Hz)")
        ax1.set_ylim(0, 400)
        ax1.grid(True, alpha=0.3)

        # ── Panel [0,1]: Pause distribution ──────────────────────────────────
        ax2 = axes[0, 1]
        labels = ["Short\n(0.3–1.0s)", "Medium\n(1.0–2.0s)", "Long\n(>2.0s)"]
        values = [
            self._wpm_pause_data["pause_counts"]["short"],
            self._wpm_pause_data["pause_counts"]["medium"],
            self._wpm_pause_data["pause_counts"]["long"]
        ]
        colors = ["#5CB85C", "#F0AD4E", "#D9534F"]
        bars   = ax2.bar(labels, values, color=colors, width=0.5, edgecolor="white")
        ax2.set_title("Pause Distribution")
        ax2.set_ylabel("Count")
        for bar, val in zip(bars, values):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=10
            )
        ax2.grid(True, alpha=0.3, axis="y")

        # ── Panel [1,0]: Top filler words ─────────────────────────────────────
        ax3 = axes[1, 0]
        if self._filler_data["filler_counts"]:
            top = dict(list(self._filler_data["filler_counts"].items())[:8])
            ax3.barh(
                list(top.keys()), list(top.values()),
                color="#5B6FA6", edgecolor="white"
            )
            ax3.set_title("Filler Word Frequency")
            ax3.set_xlabel("Count")
            ax3.invert_yaxis()
            ax3.grid(True, alpha=0.3, axis="x")
        else:
            ax3.text(
                0.5, 0.5, "No filler words detected",
                ha="center", va="center",
                transform=ax3.transAxes, fontsize=12
            )
            ax3.set_title("Filler Word Frequency")

        # ── Panel [1,1]: Summary metrics table ────────────────────────────────
        ax4 = axes[1, 1]
        ax4.axis("off")

        gross_wpm  = self._wpm_pause_data["gross_wpm"]
        net_wpm    = self._wpm_pause_data["net_wpm"]
        long_p     = self._wpm_pause_data["pause_counts"]["long"]
        filler_pct = self._filler_data["filler_ratio_%"]
        pitch_v    = self._pitch_data["variation_score_%"]

        filler_status = (
            "✓ Good"     if filler_pct < 5  else
            "⚠ High"     if filler_pct < 10 else
            "✗ Very high"
        )
        pitch_status = (
            "✓ Good"    if pitch_v >= PITCH_VARIATION_MODERATE else
            "~ Moderate" if pitch_v >= PITCH_VARIATION_MONOTONE else
            "⚠ Monotone"
        )
        pause_status = "✓ Good" if long_p == 0 else f"⚠ {long_p} long pause(s)"

        summary_data = [
            ["Gross WPM",       str(gross_wpm),   "incl. pauses"],
            ["Net WPM",         str(net_wpm),      self._wpm_label(net_wpm)],
            ["Filler ratio",    f"{filler_pct}%",  filler_status],
            ["Pitch variation", f"{pitch_v}%",     pitch_status],
            ["Long pauses",     str(long_p),       pause_status],
            ["Total words",     str(self._wpm_pause_data["total_words"]), ""],
            ["Duration",        f"{self._wpm_pause_data['speech_duration_seconds']}s", ""],
        ]

        table = ax4.table(
            cellText=summary_data,
            colLabels=["Metric", "Value", "Status"],
            loc="center",
            cellLoc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.6)
        ax4.set_title("Summary Metrics")

        plt.tight_layout()
        plt.savefig(self.chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)   # ← Always close — prevents memory accumulation

        self.logger.info(f"Dashboard saved → {self.chart_path}")
        return self.chart_path

    @staticmethod
    def _wpm_label(net_wpm: float) -> str:
        """Map net WPM value to a human-readable assessment label."""
        if   net_wpm < WPM_TOO_SLOW:   return "⚠ Too slow"
        elif net_wpm < WPM_IDEAL_LOW:  return "~ Slightly slow"
        elif net_wpm <= WPM_IDEAL_HIGH: return "✓ Good"
        else:                           return "⚠ Too fast"

    # ──────────────────────────────────────────────────────────────────────────
    # MODULE 8: Save Results
    # ──────────────────────────────────────────────────────────────────────────

    def save_results(self) -> dict:
        """
        Serialize all pipeline outputs to audio_results.json.

        JSON serialization rules:
            - Keys starting with "_" are internal (numpy arrays, raw signals).
              They are stripped here — numpy arrays are not JSON-serializable.
            - analyzed_pauses from non-lexical detection is excluded.
              It's hundreds of entries for a 10-min video — too verbose.
              The summary (total_nonlexical, fillers list) is sufficient.
            - Only long pauses are saved (not all pauses).
              Short/medium pauses are counted; their individual records add
              noise without value for the scoring engine.

        Returns:
            Final results dict (same as written to audio_results.json).

        Raises:
            RuntimeError : If any upstream module hasn't run.
        """
        if any(d is None for d in [
            self._whisper_result,
            self._wpm_pause_data,
            self._filler_data,
            self._nonlexical_data,
            self._pitch_data
        ]):
            raise RuntimeError(
                "save_results() requires all pipeline modules to have run. "
                "Call run() instead of save_results() directly."
            )

        # Strip internal fields (prefixed with "_") from pitch before saving
        clean_pitch = {
            k: v for k, v in self._pitch_data.items()
            if not k.startswith("_")
        }

        output = {
            "transcript": self._whisper_result["text"].strip(),
            "language":   self._whisper_result.get("language", "en"),
            "wpm_pause": {
                "gross_wpm":          self._wpm_pause_data["gross_wpm"],
                "net_wpm":            self._wpm_pause_data["net_wpm"],
                "total_words":        self._wpm_pause_data["total_words"],
                "speech_duration_s":  self._wpm_pause_data["speech_duration_seconds"],
                "total_pause_time_s": self._wpm_pause_data["total_pause_time_seconds"],
                "net_speaking_time_s":self._wpm_pause_data["net_speaking_time_seconds"],
                "pause_counts":       self._wpm_pause_data["pause_counts"],
                "long_pauses": [
                    p for p in self._wpm_pause_data["pauses"]
                    if p["tier"] == "long"
                ]
            },
            "fillers": self._filler_data,
            "nonlexical_fillers": {
                "total_nonlexical":      self._nonlexical_data["total_nonlexical"],
                "total_pauses_analyzed": self._nonlexical_data["total_pauses_analyzed"],
                "fillers":               self._nonlexical_data["nonlexical_fillers"],
                "thresholds_used":       self._nonlexical_data["thresholds_used"]
            },
            "pitch": clean_pitch
        }

        save_json(output, self.results_path)
        self.logger.info(f"Results saved → {self.results_path}")
        return output

    # ──────────────────────────────────────────────────────────────────────────
    # ORCHESTRATOR — run()
    # ──────────────────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Execute the full audio pipeline in the correct dependency order.

        Execution order is strict:
            extract_audio()           → must run first (produces WAV)
            transcribe()              → depends on WAV
            analyze_wpm_and_pauses()  → depends on word timestamps from Whisper
            detect_fillers()          → depends on transcript text
            detect_nonlexical_fillers() → depends on pauses + audio file
            analyze_pitch()           → depends on audio file (independent of transcript)
            generate_dashboard()      → depends on all of above
            save_results()            → serializes everything

        Returns:
            Final results dict (same as written to audio_results.json).
        """
        self.logger.info("=" * 60)
        self.logger.info("AUDIO PIPELINE — START")
        self.logger.info(f"Video  : {self.video_path}")
        self.logger.info(f"Output : {self.output_dir}")
        self.logger.info("=" * 60)

        self.extract_audio()
        self.transcribe()
        self.analyze_wpm_and_pauses()
        self.detect_fillers()
        self.detect_nonlexical_fillers()
        self.analyze_pitch()
        self.generate_dashboard()
        results = self.save_results()

        self.logger.info("=" * 60)
        self.logger.info("AUDIO PIPELINE — COMPLETE")
        self.logger.info(f"  Gross WPM      : {results['wpm_pause']['gross_wpm']}")
        self.logger.info(f"  Net WPM        : {results['wpm_pause']['net_wpm']}")
        self.logger.info(f"  Total fillers  : {results['fillers']['total_fillers']}")
        self.logger.info(f"  Non-lexical    : {results['nonlexical_fillers']['total_nonlexical']}")
        self.logger.info(f"  Pitch var      : {results['pitch']['variation_score_%']}%")
        self.logger.info(f"  Results JSON   : {self.results_path}")
        self.logger.info(f"  Dashboard PNG  : {self.chart_path}")
        self.logger.info("=" * 60)

        return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# Only executes when this file is run directly:
#     python src/audio_pipeline.py --video assets/sample_interview5.mp4
#
# When imported by another module (scoring_engine, main.py):
#     from src.audio_pipeline import AudioPipeline
#     → This block is SKIPPED. Pipeline does NOT auto-run.
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from config.settings import AUDIO_OUTPUT_DIR

    parser = argparse.ArgumentParser(
        description="Audio Pipeline — Phase 1 of AI Interview Analyzer"
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video file. Example: assets/sample_interview5.mp4"
    )
    parser.add_argument(
        "--output",
        default=AUDIO_OUTPUT_DIR,
        help=f"Directory to save outputs. Default: {AUDIO_OUTPUT_DIR}"
    )
    args = parser.parse_args()

    pipeline = AudioPipeline(
        video_path=args.video,
        output_dir=args.output
    )
    pipeline.run()
