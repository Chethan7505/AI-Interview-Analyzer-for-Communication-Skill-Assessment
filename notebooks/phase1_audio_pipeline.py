# %%


# %%
import whisper
import librosa
import cv2
import mediapipe as mp
import spacy
import pandas as pd
import streamlit
print("All imports successful ✓")

# %%
# ─── CELL 1: Imports and Configuration ───────────────────────────────────────

import os
import warnings
warnings.filterwarnings("ignore")  # suppress minor warnings cleanly

# Audio processing
import whisper          # speech-to-text
import librosa          # audio feature extraction (pitch, energy)
import librosa.display
import numpy as np      # numerical operations
import soundfile as sf  # reading/writing audio files

# Visualization
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Utilities
import re               # regex for filler word detection
import json             # for saving results later

# ─── PROJECT PATHS ────────────────────────────────────────────────────────────
# This is the ONLY place you change paths. Never hardcode paths inside functions.

VIDEO_PATH   = r"C:\Users\Chinm\input\sample_interview5.mp4"
OUTPUT_DIR   = r"C:\Users\Chinm\output"
AUDIO_PATH   = os.path.join(OUTPUT_DIR, "extracted_audio.wav")
RESULTS_PATH = os.path.join(OUTPUT_DIR, "audio_results.json")

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Video  : {VIDEO_PATH}")
print(f"Audio  : {AUDIO_PATH}")
print(f"Output : {OUTPUT_DIR}")
print("✓ Configuration loaded")

# %%
# ─── CELL 2: Extract Audio from Video ────────────────────────────────────────
# FFmpeg converts your MP4 video into a clean WAV audio file.
# WAV is uncompressed — Whisper and librosa both work best with it.
#
# Flags explained:
#   -i          : input file
#   -vn         : no video (audio only)
#   -acodec pcm_s16le : standard 16-bit PCM WAV format
#   -ar 16000   : 16,000 Hz sample rate (Whisper's native rate — important)
#   -ac 1       : mono channel (1 channel, not stereo — reduces noise)
#   -y          : overwrite output without asking

import subprocess

def extract_audio(video_path, audio_path):
    """
    Extract clean mono 16kHz WAV audio from any video file.
    This format is exactly what Whisper expects internally.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    command = [
        "ffmpeg",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-y",
        audio_path
    ]

    print("Extracting audio...")
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    if result.returncode != 0:
        error_msg = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg failed:\n{error_msg}")

    file_size_kb = os.path.getsize(audio_path) / 1024
    print(f"✓ Audio extracted: {audio_path}")
    print(f"  File size : {file_size_kb:.1f} KB")
    return audio_path


# Run it
extract_audio(VIDEO_PATH, AUDIO_PATH)

# %%
# ─── CELL 3: Speech-to-Text with Whisper ─────────────────────────────────────
#
# MODEL CHOICE EXPLAINED (important for your hardware):
#
#   whisper "tiny"   → fastest, ~39M params, 74% accuracy  ← too weak
#   whisper "base"   → fast,    ~74M params, 83% accuracy  ← good start
#   whisper "small"  → slower,  ~244M params, 89% accuracy ← best for your GPU
#   whisper "medium" → slow,    ~769M params, 92% accuracy ← might hit VRAM limit
#   whisper "large"  → very slow, 1.5B params, 95% accuracy ← too heavy for 4GB GPU
#
# We use "small" — best accuracy your hardware can reliably handle.
# First run downloads the model (~461 MB). Subsequent runs use cached version.

def transcribe_audio(audio_path, model_size="small"):
    """
    Transcribe audio using Whisper.
    Returns full transcript text AND word-level segments with timestamps.
    Timestamps are critical — we use them for WPM and pause detection.
    """
    print(f"Loading Whisper '{model_size}' model...")
    print("(First run downloads ~461 MB — be patient)")

    model = whisper.load_model(model_size)
    print("✓ Model loaded")

    print("Transcribing... (this takes 10–60 seconds depending on video length)")

    # word_timestamps=True gives us per-word timing — essential for pause detection
    result = model.transcribe(
        audio_path,
        language="en",           # force English — faster and more accurate
        word_timestamps=True,    # get start/end time for every word
        verbose=False
    )

    print("✓ Transcription complete")
    return result


# Run transcription
whisper_result = transcribe_audio(AUDIO_PATH)

# ─── Display results ──────────────────────────────────────────────────────────
print("\n" + "="*60)
print("TRANSCRIPT")
print("="*60)
print(whisper_result["text"].strip())
print("="*60)
print(f"\nTotal segments : {len(whisper_result['segments'])}")

# %%
# ─── CELL 4: WPM and Pause Detection ─────────────────────────────────────────
#
# HOW WPM WORKS HERE:
#   We count total words in transcript ÷ total speaking duration in minutes.
#   NOT total video duration — only the time where speech occurs.
#   This gives a real speaking pace, not an average diluted by silence.
#
# HOW PAUSE DETECTION WORKS:
#   Whisper gives us word-level timestamps.
#   A "pause" = gap between end of one word and start of next word.
#   We classify pauses into three tiers:
#     Short  : 0.3s – 1.0s  (natural breath, comma pause)
#     Medium : 1.0s – 2.0s  (sentence boundary, thinking pause)
#     Long   : > 2.0s       (hesitation, loss of thought — flag these)


  
 # ─── CELL 4: WPM and Pause Detection (UPDATED — Net + Gross WPM) ─────────────

PAUSE_THRESHOLDS = {
    "short":  (0.3, 1.0),
    "medium": (1.0, 2.0),
    "long":   (2.0, float("inf"))
}

def analyze_wpm_and_pauses(whisper_result):
    """
    Extracts both GROSS WPM (includes pauses) and NET WPM (excludes pauses).

    Gross WPM = what the listener experiences (pace perception)
    Net WPM   = actual articulation speed (speaking ability)
    Both matter. Reporting only one misleads the user.
    """
    # ── Extract all words with timing ─────────────────────────────────────────
    words = []
    for segment in whisper_result["segments"]:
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
        print("⚠ Not enough word timestamps — check transcription")
        return None

    total_words  = len(words)
    speech_start = words[0]["start"]
    speech_end   = words[-1]["end"]
    total_duration_sec = speech_end - speech_start

    # ── Detect all pauses ─────────────────────────────────────────────────────
    pauses = []
    total_pause_time = 0.0

    for i in range(1, len(words)):
        gap = round(words[i]["start"] - words[i-1]["end"], 3)

        if gap >= PAUSE_THRESHOLDS["short"][0]:
            if   gap < PAUSE_THRESHOLDS["medium"][0]: tier = "short"
            elif gap < PAUSE_THRESHOLDS["long"][0]:   tier = "medium"
            else:                                      tier = "long"

            pauses.append({
                "after_word":  words[i-1]["word"],
                "before_word": words[i]["word"],
                "gap_seconds": gap,
                "tier":        tier,
                "timestamp":   words[i-1]["end"]
            })
            total_pause_time += gap

    # ── Calculate both WPM values ─────────────────────────────────────────────
    duration_min_gross = total_duration_sec / 60.0
    duration_min_net   = (total_duration_sec - total_pause_time) / 60.0

    gross_wpm = round(total_words / duration_min_gross, 1) if duration_min_gross > 0 else 0
    net_wpm   = round(total_words / duration_min_net,   1) if duration_min_net   > 0 else 0

    # ── Pause summary ─────────────────────────────────────────────────────────
    pause_counts = {"short": 0, "medium": 0, "long": 0}
    for p in pauses:
        pause_counts[p["tier"]] += 1

    results = {
        "total_words":             total_words,
        "speech_duration_seconds": round(total_duration_sec, 2),
        "total_pause_time_seconds":round(total_pause_time, 2),
        "net_speaking_time_seconds":round(total_duration_sec - total_pause_time, 2),
        "gross_wpm":               gross_wpm,   # includes pauses
        "net_wpm":                 net_wpm,     # excludes pauses
        "pauses":                  pauses,
        "pause_counts":            pause_counts,
        "words":                   words
    }

    return results


# Run analysis
wpm_pause_data = analyze_wpm_and_pauses(whisper_result)

# ── Print summary ──────────────────────────────────────────────────────────────
print("="*60)
print("WPM + PAUSE ANALYSIS")
print("="*60)
print(f"Total words            : {wpm_pause_data['total_words']}")
print(f"Total duration         : {wpm_pause_data['speech_duration_seconds']}s")
print(f"Total pause time       : {wpm_pause_data['total_pause_time_seconds']}s")
print(f"Net speaking time      : {wpm_pause_data['net_speaking_time_seconds']}s")
print()
print(f"Gross WPM (with pauses): {wpm_pause_data['gross_wpm']}  ← listener's perception")
print(f"Net WPM   (no pauses)  : {wpm_pause_data['net_wpm']}   ← actual speaking speed")
print()
print(f"Pause breakdown:")
print(f"  Short  (0.3–1.0s) : {wpm_pause_data['pause_counts']['short']}")
print(f"  Medium (1.0–2.0s) : {wpm_pause_data['pause_counts']['medium']}")
print(f"  Long   (>2.0s)    : {wpm_pause_data['pause_counts']['long']}")

long_pauses = [p for p in wpm_pause_data["pauses"] if p["tier"] == "long"]
if long_pauses:
    print(f"\nLong pauses (problem areas):")
    for p in long_pauses:
        print(f"  {p['gap_seconds']}s gap at {p['timestamp']}s  "
              f"— after '{p['after_word']}', before '{p['before_word']}'")

# %%
# ─── CELL 5: Filler Word Detection ───────────────────────────────────────────
#
# Filler words are words spoken to fill silence while thinking.
# They indicate hesitation and reduce perceived confidence.
# We detect them directly from the Whisper transcript.
#
# Strategy: regex match on full transcript (case-insensitive)
# We count occurrences AND record their positions in the text.

FILLER_WORDS = [
    "um", "uh", "uhh", "umm",
    "like", "you know", "you know what i mean",
    "basically", "literally", "actually",
    "kind of", "sort of", "i mean",
    "so", "right", "okay", "well",
    "hmm", "er", "ah"
]

def detect_fillers(whisper_result, filler_list):
    """
    Detect filler words in transcript.
    Returns count per filler word and total count.
    """
    transcript = whisper_result["text"].lower()

    filler_counts = {}
    total_fillers = 0

    for filler in filler_list:
        # Word boundary match — "like" won't match "likewise"
        pattern = r'\b' + re.escape(filler) + r'\b'
        matches = re.findall(pattern, transcript)
        count = len(matches)
        if count > 0:
            filler_counts[filler] = count
            total_fillers += count

    # Sort by frequency descending
    filler_counts = dict(
        sorted(filler_counts.items(), key=lambda x: x[1], reverse=True)
    )

    total_words = len(transcript.split())
    filler_ratio = (total_fillers / total_words * 100) if total_words > 0 else 0

    return {
        "filler_counts":  filler_counts,
        "total_fillers":  total_fillers,
        "filler_ratio_%": round(filler_ratio, 2)
    }


# Run detection
filler_data = detect_fillers(whisper_result, FILLER_WORDS)

# ── Print results ─────────────────────────────────────────────────────────────
print("="*60)
print("FILLER WORD ANALYSIS")
print("="*60)
print(f"Total filler words : {filler_data['total_fillers']}")
print(f"Filler ratio       : {filler_data['filler_ratio_%']}% of all words")
print()
if filler_data["filler_counts"]:
    print("Breakdown:")
    for word, count in filler_data["filler_counts"].items():
        bar = "█" * count
        print(f"  '{word}': {count}  {bar}")
else:
    print("No filler words detected.")

# %%
# ─── CELL 5B: Non-Lexical Filler Detection (Audio-Level) ─────────────────────
#
# WHAT WE ARE DETECTING:
#   "Ah", "Um", "Uh", "Hmm", "Hu", "Hm" — voiced sounds that Whisper drops
#   These are called non-lexical fillers or hesitation sounds.
#
# HOW IT WORKS:
#   Step 1: Take every pause window we detected in Cell 4
#   Step 2: Extract that slice of the raw audio signal
#   Step 3: Measure two things in that slice:
#           - RMS energy  → is there sound at all?
#           - Zero crossing rate (ZCR) → is it voiced (low ZCR) or noise (high ZCR)?
#   Step 4: If energy is above silence threshold AND ZCR is low → voiced sound = filler
#
# WHY ZCR:
#   Voiced sounds (vowels, hums) have LOW zero crossing rate — the signal is smooth
#   Silence and noise have HIGH zero crossing rate — the signal oscillates rapidly
#   This is a simple but effective discriminator for voiced vs unvoiced

def detect_nonlexical_fillers(audio_path, pause_list, 
                               energy_threshold=0.002, 
                               zcr_threshold=0.15):
    """
    Detect non-lexical fillers (uh, um, ah, hmm) by analyzing audio
    during pause windows detected by Whisper timestamps.
    
    Parameters:
        audio_path      : path to 16kHz WAV file
        pause_list      : list of pause dicts from wpm_pause_data["pauses"]
        energy_threshold: minimum RMS energy to be considered voiced (not silence)
        zcr_threshold   : maximum ZCR to be considered voiced (not noise)
    
    Returns:
        dict with detected non-lexical fillers and their timestamps
    """
    # Load audio
    y, sr = librosa.load(audio_path, sr=16000)
    total_samples = len(y)
    
    nonlexical_fillers = []
    analyzed_pauses    = []
    
    for pause in pause_list:
        start_sec = pause["timestamp"]        # end of previous word
        end_sec   = start_sec + pause["gap_seconds"]  # start of next word
        
        # Add small margin to avoid word boundary artifacts
        margin    = 0.05  # 50ms margin on each side
        start_sec = start_sec + margin
        end_sec   = end_sec   - margin
        
        # Skip if pause is too short after margin removal
        if end_sec - start_sec < 0.15:
            continue
        
        # Convert time to sample indices
        start_sample = int(start_sec * sr)
        end_sample   = int(end_sec   * sr)
        
        # Clamp to audio bounds
        start_sample = max(0, min(start_sample, total_samples - 1))
        end_sample   = max(0, min(end_sample,   total_samples))
        
        if start_sample >= end_sample:
            continue
        
        # Extract audio slice for this pause window
        slice_audio = y[start_sample:end_sample]
        
        if len(slice_audio) < 10:
            continue
        
        # ── Measure 1: RMS Energy ─────────────────────────────────────────────
        # RMS = root mean square = average loudness of the slice
        rms_energy = float(np.sqrt(np.mean(slice_audio ** 2)))
        
        # ── Measure 2: Zero Crossing Rate ────────────────────────────────────
        # How many times does the signal cross zero per frame?
        # Low = voiced/smooth, High = noise/silence
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(
            slice_audio, 
            frame_length=512, 
            hop_length=128
        )))
        
        # ── Classification ────────────────────────────────────────────────────
        is_voiced = (rms_energy > energy_threshold) and (zcr < zcr_threshold)
        
        pause_info = {
            "timestamp":   round(start_sec, 2),
            "duration_s":  round(pause["gap_seconds"], 2),
            "after_word":  pause["after_word"],
            "rms_energy":  round(rms_energy, 5),
            "zcr":         round(zcr, 4),
            "is_filler":   is_voiced,
            "tier":        pause["tier"]
        }
        analyzed_pauses.append(pause_info)
        
        if is_voiced:
            nonlexical_fillers.append(pause_info)
    
    return {
        "nonlexical_fillers":       nonlexical_fillers,
        "total_nonlexical":         len(nonlexical_fillers),
        "total_pauses_analyzed":    len(analyzed_pauses),
        "analyzed_pauses":          analyzed_pauses,
        "thresholds_used": {
            "energy_threshold": energy_threshold,
            "zcr_threshold":    zcr_threshold
        }
    }


# Run detection
# We pass ALL pauses (not just long ones) because um/uh happen in short pauses too
all_pauses = wpm_pause_data["pauses"]

nonlexical_data = detect_nonlexical_fillers(AUDIO_PATH, all_pauses)

# ── Print results ─────────────────────────────────────────────────────────────
print("="*60)
print("NON-LEXICAL FILLER DETECTION (Audio-Level)")
print("="*60)
print(f"Pauses analyzed        : {nonlexical_data['total_pauses_analyzed']}")
print(f"Non-lexical fillers    : {nonlexical_data['total_nonlexical']}")
print()

if nonlexical_data["nonlexical_fillers"]:
    print("Detected fillers (uh/um/ah/hmm type sounds):")
    for f in nonlexical_data["nonlexical_fillers"]:
        print(f"  At {f['timestamp']}s | {f['duration_s']}s long | "
              f"after '{f['after_word']}' | "
              f"energy={f['rms_energy']} zcr={f['zcr']}")
else:
    print("No non-lexical fillers detected in pause windows.")

print()
print("All pause analysis (for calibration):")
print(f"{'Time':>6} | {'Gap':>5} | {'Energy':>8} | {'ZCR':>6} | {'Filler?':>8}")
print("-" * 45)
for p in nonlexical_data["analyzed_pauses"]:
    flag = "✓ YES" if p["is_filler"] else "  no"
    print(f"{p['timestamp']:>6.2f}s | {p['duration_s']:>4.2f}s | "
          f"{p['rms_energy']:>8.5f} | {p['zcr']:>6.4f} | {flag:>8}")

# %%
# ─── CELL 6: Pitch Variation Analysis ────────────────────────────────────────
#
# WHAT IS PITCH:
#   Pitch = fundamental frequency of voice = how high or low you sound (Hz)
#   Measured in Hz (Hertz). Normal speech: 85–255 Hz for men, 165–255 Hz for women.
#
# WHY IT MATTERS:
#   Low pitch variation = monotone voice = sounds boring, robotic, unconfident
#   High pitch variation = expressive voice = sounds engaging, confident
#
# HOW WE MEASURE IT:
#   librosa's pyin algorithm extracts the fundamental frequency (f0) over time.
#   We compute: mean, std deviation, and a variation score.
#   Higher std deviation = more expressive = better.

def analyze_pitch(audio_path):
    """
    Extract pitch (f0) over time using librosa's pyin algorithm.
    pyin is more accurate than the older yin algorithm, handles silence better.
    """
    print("Loading audio for pitch analysis...")

    # Load at native sample rate (we already have 16kHz WAV)
    y, sr = librosa.load(audio_path, sr=16000)

    print("Extracting pitch (f0)... this takes ~10 seconds")

    # pyin parameters:
    #   fmin: minimum expected pitch (human voice floor)
    #   fmax: maximum expected pitch (human voice ceiling)
    #   frame_length: analysis window size
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),   # ~65 Hz
        fmax=librosa.note_to_hz("C7"),   # ~2093 Hz
        sr=sr,
        frame_length=2048
    )

    # voiced_flag = True where speech is detected (not silence/noise)
    # We only analyze pitch during actual speech
    voiced_f0 = f0[voiced_flag]

    if len(voiced_f0) == 0:
        print("⚠ No voiced frames detected — check audio quality")
        return None

    # ── Compute statistics ────────────────────────────────────────────────────
    pitch_mean    = float(np.nanmean(voiced_f0))
    pitch_std     = float(np.nanstd(voiced_f0))
    pitch_min     = float(np.nanmin(voiced_f0))
    pitch_max     = float(np.nanmax(voiced_f0))

    # Variation score: std/mean × 100 (coefficient of variation as %)
    # Higher = more expressive. Below 15% = monotone concern.
    variation_score = (pitch_std / pitch_mean * 100) if pitch_mean > 0 else 0

    results = {
        "pitch_mean_hz":     round(pitch_mean, 2),
        "pitch_std_hz":      round(pitch_std,  2),
        "pitch_min_hz":      round(pitch_min,  2),
        "pitch_max_hz":      round(pitch_max,  2),
        "variation_score_%": round(variation_score, 2),
        "f0":                f0,
        "voiced_flag":       voiced_flag,
        "sr":                sr,
        "duration_seconds":  round(len(y) / sr, 2)
    }

    return results


# Run pitch analysis
pitch_data = analyze_pitch(AUDIO_PATH)

# ── Print results ─────────────────────────────────────────────────────────────
print("="*60)
print("PITCH VARIATION ANALYSIS")
print("="*60)
print(f"Mean pitch  : {pitch_data['pitch_mean_hz']} Hz")
print(f"Std dev     : {pitch_data['pitch_std_hz']} Hz")
print(f"Range       : {pitch_data['pitch_min_hz']} – {pitch_data['pitch_max_hz']} Hz")
print(f"Variation % : {pitch_data['variation_score_%']}%")
print()

v = pitch_data["variation_score_%"]
if v < 10:
    print("⚠ Monotone — very low pitch variation. Speak more expressively.")
elif v < 20:
    print("~ Moderate variation — acceptable but room to improve.")
else:
    print("✓ Good pitch variation — expressive and engaging.")

# %%

# ─── CELL 7: Visualizations ───────────────────────────────────────────────────

def plot_audio_dashboard(wpm_pause_data, filler_data, pitch_data, whisper_result):

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Audio Analysis Dashboard — Phase 1", fontsize=14, fontweight="bold")

    # ── Plot 1: Pitch over time ───────────────────────────────────────────────
    ax1 = axes[0, 0]
    f0    = pitch_data["f0"]
    sr    = pitch_data["sr"]
    times = librosa.times_like(f0, sr=sr)
    ax1.plot(times, f0, color="#5B6FA6", linewidth=0.8, alpha=0.9)
    ax1.set_title("Pitch (f0) Over Time")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Frequency (Hz)")
    ax1.set_ylim(0, 400)
    ax1.grid(True, alpha=0.3)

    # ── Plot 2: Pause distribution ────────────────────────────────────────────
    ax2 = axes[0, 1]
    pause_labels = ["Short\n(0.3–1.0s)", "Medium\n(1.0–2.0s)", "Long\n(>2.0s)"]
    pause_values = [
        wpm_pause_data["pause_counts"]["short"],
        wpm_pause_data["pause_counts"]["medium"],
        wpm_pause_data["pause_counts"]["long"]
    ]
    colors = ["#5CB85C", "#F0AD4E", "#D9534F"]
    bars = ax2.bar(pause_labels, pause_values, color=colors, width=0.5, edgecolor="white")
    ax2.set_title("Pause Distribution")
    ax2.set_ylabel("Count")
    for bar, val in zip(bars, pause_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 str(val), ha="center", va="bottom", fontsize=10)
    ax2.grid(True, alpha=0.3, axis="y")

    # ── Plot 3: Top filler words ──────────────────────────────────────────────
    ax3 = axes[1, 0]
    if filler_data["filler_counts"]:
        top_fillers = dict(list(filler_data["filler_counts"].items())[:8])
        ax3.barh(list(top_fillers.keys()), list(top_fillers.values()),
                 color="#5B6FA6", edgecolor="white")
        ax3.set_title("Filler Word Frequency")
        ax3.set_xlabel("Count")
        ax3.invert_yaxis()
        ax3.grid(True, alpha=0.3, axis="x")
    else:
        ax3.text(0.5, 0.5, "No filler words detected",
                 ha="center", va="center", transform=ax3.transAxes, fontsize=12)
        ax3.set_title("Filler Word Frequency")

    # ── Plot 4: Key metrics summary ───────────────────────────────────────────
    ax4 = axes[1, 1]
    ax4.axis("off")

    gross_wpm  = wpm_pause_data["gross_wpm"]
    net_wpm    = wpm_pause_data["net_wpm"]
    if net_wpm >= 120 and net_wpm <= 160:
        wpm_status = "✓ Good"
    elif net_wpm > 160:
        wpm_status = "⚠ Too fast"
    elif net_wpm >= 90:
        wpm_status = "~ Slightly slow"   # articulation OK, pauses are the issue
    else:
        wpm_status = "⚠ Too slow"
    filler_pct = filler_data["filler_ratio_%"]
    filler_status = "✓ Good" if filler_pct < 5 else ("⚠ High" if filler_pct < 10 else "✗ Very high")

    pitch_v = pitch_data["variation_score_%"]
    pitch_status = "✓ Good" if pitch_v >= 20 else ("~ Moderate" if pitch_v >= 10 else "⚠ Monotone")

    long_p = wpm_pause_data["pause_counts"]["long"]
    pause_status = "✓ Good" if long_p == 0 else (f"⚠ {long_p} long pause(s)")

    summary = [
        ["Metric",            "Value",              "Status"],
        ["Gross WPM",         f"{gross_wpm}",        "incl. pauses"],
        ["Net WPM",           f"{net_wpm}",          wpm_status],
        ["Filler ratio",      f"{filler_pct}%",     filler_status],
        ["Pitch variation",   f"{pitch_v}%",        pitch_status],
        ["Long pauses",       f"{long_p}",          pause_status],
        ["Total words",       f"{wpm_pause_data['total_words']}", ""],
        ["Duration",          f"{wpm_pause_data['speech_duration_seconds']}s", ""],
    ]

    table = ax4.table(cellText=summary[1:], colLabels=summary[0],
                      loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.6)
    ax4.set_title("Summary Metrics")

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "audio_dashboard.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✓ Chart saved: {plot_path}")


plot_audio_dashboard(wpm_pause_data, filler_data, pitch_data, whisper_result)

# %%
# ─── CELL 8: Save All Results ─────────────────────────────────────────────────
# Save structured results as JSON.
# This becomes the input to Phase 4 (scoring engine) and Phase 5 (dashboard).
# Every phase outputs JSON — they talk to each other through files.

def save_results(whisper_result, wpm_pause_data, filler_data, nonlexical_data, pitch_data, output_path):

    # Remove numpy arrays before JSON serialization (not serializable)
    clean_pitch = {
        k: v for k, v in pitch_data.items()
        if k not in ("f0", "voiced_flag")
    }

    output = {
        "transcript": whisper_result["text"].strip(),
        "language":   whisper_result.get("language", "en"),
        "wpm_pause":  {
        "gross_wpm":        wpm_pause_data["gross_wpm"],
        "net_wpm":          wpm_pause_data["net_wpm"],
        "total_words":      wpm_pause_data["total_words"],
        "speech_duration":  wpm_pause_data["speech_duration_seconds"],
        "total_pause_time": wpm_pause_data["total_pause_time_seconds"],
        "net_speaking_time":wpm_pause_data["net_speaking_time_seconds"],
        "pause_counts":     wpm_pause_data["pause_counts"],
        "long_pauses":      [p for p in wpm_pause_data["pauses"] if p["tier"] == "long"]
        },
        "fillers":    filler_data,
        "nonlexical_fillers": nonlexical_data,
        "pitch":      clean_pitch
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"✓ Results saved: {output_path}")
    return output

# REPLACE — match the function signature exactly:
# def save_results(whisper_result, wpm_pause_data, filler_data, nonlexical_data, pitch_data, output_path)
final_results = save_results(
    whisper_result, wpm_pause_data, filler_data, nonlexical_data, pitch_data, RESULTS_PATH
)

print("\n" + "="*60)
print("PHASE 1 COMPLETE")
print("="*60)
print(f"Transcript  : {len(final_results['transcript'].split())} words")
print(f"Gross WPM   : {final_results['wpm_pause']['gross_wpm']}")
print(f"Net WPM     : {final_results['wpm_pause']['net_wpm']}")
print(f"Pauses      : {final_results['wpm_pause']['pause_counts']}")
print(f"Fillers     : {final_results['fillers']['total_fillers']} total")
print(f"Pitch var   : {final_results['pitch']['variation_score_%']}%")
print(f"\nJSON saved  : {RESULTS_PATH}")
print(f"Chart saved : {OUTPUT_DIR}\\audio_dashboard.png")


