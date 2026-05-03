"""
recorder.py — Video Recorder Component + TTS
=============================================
Recording strategy:
  - streamlit-webrtc handles camera/microphone inside Streamlit natively
  - No new tabs, no iframe permission issues
  - WebRtcMode.SENDONLY: browser sends frames to server, no playback stream
  - Raw av.VideoFrame + av.AudioFrame collected in thread-safe queues
  - On Stop: frames muxed into .webm file via PyAV
  - Pipeline picks up the saved file exactly as before

TTS: edge-tts → en-US-JennyNeural (online)
     Silent fallback when offline
"""

import asyncio
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional
import sys

import av
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger
logger = get_logger("recorder")

# ── STUN servers so WebRTC works on LAN/localhost ─────────────────────────────
RTC_CONFIG = RTCConfiguration(
    iceServers=[{"urls": ["stun:stun.l.google.com:19302"]}]
)


# ============================================================================
# TTS
# ============================================================================

def speak_text(text: str, output_path: Optional[str] = None) -> Optional[str]:
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".mp3")

    async def _gen():
        import edge_tts
        communicate = edge_tts.Communicate(text, "en-US-JennyNeural", rate="-5%")
        await communicate.save(output_path)

    try:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                raise RuntimeError
            loop.run_until_complete(_gen())
        except RuntimeError:
            asyncio.run(_gen())
        return output_path
    except Exception as e:
        logger.warning(f"TTS failed (offline?): {e}")
        return None


def render_tts_player(question_text: str, question_id: str) -> None:
    cache_key = f"tts_{question_id}"
    if cache_key not in st.session_state:
        with st.spinner("🔊 Preparing audio..."):
            path = speak_text(question_text)
            st.session_state[cache_key] = path

    path = st.session_state.get(cache_key)
    if path and Path(path).exists():
        with open(path, "rb") as f:
            st.audio(f.read(), format="audio/mp3", autoplay=True)
    else:
        st.caption("⚠️ Audio unavailable (offline) — read the question above.")


# ============================================================================
# FRAME COLLECTOR
# Thread-safe queues that receive frames from the webrtc callback thread
# and hold them until the main thread saves them to disk.
# ============================================================================

class FrameCollector:
    """
    Collects raw video and audio frames from streamlit-webrtc callbacks.
    Thread-safe: callback thread writes, main thread reads.
    """

    def __init__(self):
        self._video_q: queue.Queue = queue.Queue()
        self._audio_q: queue.Queue = queue.Queue()
        self._recording = False
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            # Drain any leftover frames from previous question
            while not self._video_q.empty():
                self._video_q.get_nowait()
            while not self._audio_q.empty():
                self._audio_q.get_nowait()
            self._recording = True

    def stop(self):
        with self._lock:
            self._recording = False

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def add_video(self, frame: av.VideoFrame):
        if self._recording:
            self._video_q.put_nowait(frame)

    def add_audio(self, frame: av.AudioFrame):
        if self._recording:
            self._audio_q.put_nowait(frame)

    def save_to_file(self, output_path: str) -> bool:
        """
        Mux collected frames into a .webm file using PyAV.
        Returns True on success, False if no frames were collected.
        """
        video_frames = []
        audio_frames = []

        while not self._video_q.empty():
            try:
                video_frames.append(self._video_q.get_nowait())
            except queue.Empty:
                break

        while not self._audio_q.empty():
            try:
                audio_frames.append(self._audio_q.get_nowait())
            except queue.Empty:
                break

        if not video_frames:
            logger.warning("No video frames collected — recording may be empty")
            return False

        logger.info(
            f"Saving recording: {len(video_frames)} video frames, "
            f"{len(audio_frames)} audio frames → {output_path}"
        )

        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)

            container = av.open(output_path, mode="w", format="webm")

            # ── Video stream ──────────────────────────────────────────────────
            vstream = container.add_stream("vp8", rate=15)
            vstream.width   = video_frames[0].width
            vstream.height  = video_frames[0].height
            vstream.pix_fmt = "yuv420p"

            # ── Audio stream (only if we have audio) ──────────────────────────
            astream = None
            if audio_frames:
                astream = container.add_stream("opus")

            # ── Write video frames ────────────────────────────────────────────
            for i, vf in enumerate(video_frames):
                vf_yuv = vf.reformat(format="yuv420p")
                packet = vstream.encode(vf_yuv)
                if packet:
                    container.mux(packet)

            # Flush video encoder
            for packet in vstream.encode():
                container.mux(packet)

            # ── Write audio frames ────────────────────────────────────────────
            if astream and audio_frames:
                for af in audio_frames:
                    packets = astream.encode(af)
                    if packets:
                        container.mux(packets)
                for packet in astream.encode():
                    container.mux(packet)

            container.close()

            size_kb = Path(output_path).stat().st_size / 1024
            logger.info(f"Recording saved: {size_kb:.1f} KB")
            return True

        except Exception as e:
            logger.error(f"Failed to save recording: {e}")
            return False


# ============================================================================
# STREAMLIT COMPONENT
# ============================================================================

def get_collector(question_id: str) -> FrameCollector:
    """One FrameCollector per question, stored in session state."""
    key = f"collector_{question_id}"
    if key not in st.session_state:
        st.session_state[key] = FrameCollector()
    return st.session_state[key]


def render_recorder(
    question_id: str,
    time_limit_seconds: int,
    server=None,          # kept for API compatibility — unused with webrtc
    height: int = 420,
) -> None:
    """
    Render an in-Streamlit video recorder using streamlit-webrtc.
    Camera and microphone work natively — no new tabs needed.

    State keys used (all prefixed with question_id):
        rec_state_{qid}  : "idle" | "recording" | "stopped" | "saved"
        rec_start_{qid}  : float timestamp when recording started
        rec_path_{qid}   : str path to saved .webm file
    """
    collector  = get_collector(question_id)
    state_key  = f"rec_state_{question_id}"
    start_key  = f"rec_start_{question_id}"
    path_key   = f"rec_path_{question_id}"

    if state_key not in st.session_state:
        st.session_state[state_key] = "idle"

    rec_state = st.session_state[state_key]

    # ── WebRTC streamer ───────────────────────────────────────────────────────
    # SENDONLY: browser sends camera+mic to server. Server collects frames.
    # We don't send anything back so there's no echo or playback stream.

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        collector.add_video(frame)
        return frame  # must return a frame even in SENDONLY

    def audio_frame_callback(frame: av.AudioFrame) -> av.AudioFrame:
        collector.add_audio(frame)
        return frame

    ctx = webrtc_streamer(
        key=f"webrtc_{question_id}",
        mode=WebRtcMode.SENDONLY,
        rtc_configuration=RTC_CONFIG,
        video_frame_callback=video_frame_callback,
        audio_frame_callback=audio_frame_callback,
        media_stream_constraints={
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
            "audio": True,
        },
        async_processing=True,
    )

    # ── Recording controls ────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)

    if ctx.state.playing:
        # WebRTC is active — show recording controls
        col_start, col_stop = st.columns(2)

        with col_start:
            if rec_state == "idle":
                if st.button(
                    "🔴 Start Recording",
                    key=f"start_btn_{question_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    collector.start()
                    st.session_state[state_key] = "recording"
                    st.session_state[start_key] = time.time()
                    st.rerun()

        with col_stop:
            if rec_state == "recording":
                elapsed = int(time.time() - st.session_state.get(start_key, time.time()))
                remaining = max(0, time_limit_seconds - elapsed)

                if st.button(
                    f"⏹ Stop & Submit  ({remaining}s left)",
                    key=f"stop_btn_{question_id}",
                    type="secondary",
                    use_container_width=True,
                ):
                    collector.stop()
                    st.session_state[state_key] = "stopped"
                    st.rerun()

        # ── Status display ────────────────────────────────────────────────────
        if rec_state == "idle":
            st.info("Camera connected. Press **Start Recording** when ready.")

        elif rec_state == "recording":
            elapsed  = int(time.time() - st.session_state.get(start_key, time.time()))
            remaining = max(0, time_limit_seconds - elapsed)

            st.markdown(
                f"""
                <div style="background:#0d2119; border:1px solid #3fb950;
                     border-radius:8px; padding:12px; text-align:center;">
                    <span style="color:#f85149; font-size:12px;">⏺ RECORDING</span>
                    <span style="color:#e3b341; font-size:20px; font-weight:bold;
                          margin-left:16px; font-variant-numeric:tabular-nums;">
                        {elapsed // 60:02d}:{elapsed % 60:02d}
                    </span>
                    <span style="color:#8b949e; font-size:12px; margin-left:16px;">
                        {remaining}s remaining
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Auto-stop when time limit reached
            if elapsed >= time_limit_seconds:
                collector.stop()
                st.session_state[state_key] = "stopped"
                st.rerun()

            # Rerun every 2s to update timer
            time.sleep(2)
            st.rerun()

        elif rec_state == "stopped":
            # Save frames to file
            with st.spinner("Saving recording..."):
                output_path = str(
                    PROJECT_ROOT / "output" / "recordings" / f"{question_id}.webm"
                )
                ok = collector.save_to_file(output_path)

            if ok:
                st.session_state[path_key]   = output_path
                st.session_state[state_key]  = "saved"
                st.success("✅ Recording saved. Submitting for analysis...")
                st.rerun()
            else:
                st.error("Recording failed — no frames captured. Try again.")
                st.session_state[state_key] = "idle"

        elif rec_state == "saved":
            path = st.session_state.get(path_key, "")
            size = Path(path).stat().st_size / 1024 if path and Path(path).exists() else 0
            st.success(f"✅ Answer recorded ({size:.0f} KB). Processing in background.")

    else:
        # WebRTC not yet started
        if rec_state == "recording":
            # Connection dropped mid-recording
            collector.stop()
            st.session_state[state_key] = "idle"
            st.warning("Connection lost. Please reconnect and try again.")
        else:
            st.info("👆 Click **START** above to connect camera and microphone.")


def get_saved_recording(question_id: str) -> Optional[str]:
    """
    Returns path to saved recording if available, None otherwise.
    Used by interview_mode.py instead of server.check_received().
    """
    path_key  = f"rec_path_{question_id}"
    state_key = f"rec_state_{question_id}"

    if st.session_state.get(state_key) == "saved":
        path = st.session_state.get(path_key)
        if path and Path(path).exists():
            return path
    return None


def clear_recording(question_id: str):
    """Reset recorder state for a question. Call after submitting to pipeline."""
    for key in [f"rec_state_{question_id}", f"rec_start_{question_id}",
                f"rec_path_{question_id}", f"collector_{question_id}"]:
        st.session_state.pop(key, None)


# ============================================================================
# LEGACY — kept so InterviewServer references in interview_mode.py don't break
# ============================================================================

class InterviewServer:
    """Stub — no longer used. Kept to avoid import errors."""
    def __init__(self, *a, **kw):
        self.port = 0
    def check_received(self, qid): return None
    def clear(self, qid): pass


def get_interview_server(recordings_dir: str) -> InterviewServer:
    return InterviewServer()