"""
recorder.py — Video Recorder Component + TTS Question Reader
=============================================================
Two responsibilities:
  1. TTS: Speak interview questions using edge-tts (en-US-JennyNeural)
  2. Recording: HTML5 MediaRecorder in browser → local HTTP server → saved file

Recording flow:
  Python starts a tiny HTTP server in a daemon thread on a random local port.
  The Streamlit component renders an HTML5 MediaRecorder UI.
  Browser records video+audio, on stop POSTs the blob (base64) to the server.
  Server saves to disk. Python checks if the file exists.

Why not streamlit-webrtc?
  Requires STUN/TURN server for non-localhost. Too fragile for offline use.

Why not save to Downloads + re-upload?
  Bad UX. The HTTP server approach is seamless — user just presses Stop.
"""

import asyncio
import base64
import http.server
import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger

logger = get_logger("recorder")


# ============================================================================
# TTS — edge-tts
# ============================================================================

def speak_text(text: str, output_path: Optional[str] = None) -> Optional[str]:
    """
    Convert text to speech using edge-tts (en-US-JennyNeural).
    Saves MP3 to output_path (or a temp file if None).
    Returns path to the generated MP3, or None on failure.

    Called synchronously from Streamlit — runs asyncio internally.
    """
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".mp3")

    async def _generate():
        try:
            import edge_tts
            communicate = edge_tts.Communicate(
                text, "en-US-JennyNeural", rate="-5%", volume="+0%"
            )
            await communicate.save(output_path)
        except Exception as e:
            logger.error(f"TTS generation failed: {e}")
            raise

    try:
        # Handle event loop safely in both Streamlit and plain Python
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                raise RuntimeError("closed")
            loop.run_until_complete(_generate())
        except RuntimeError:
            asyncio.run(_generate())

        logger.info(f"TTS generated → {output_path}")
        return output_path
    except Exception as e:
        logger.warning(f"TTS failed (silent fallback): {e}")
        return None


def render_tts_player(question_text: str, question_id: str) -> None:
    """
    Generate TTS for a question and render an auto-playing audio widget.
    Caches the audio file in session_state to avoid re-generation on rerun.
    """
    cache_key = f"tts_audio_{question_id}"

    if cache_key not in st.session_state:
        with st.spinner("🔊 Generating audio..."):
            audio_path = speak_text(question_text)
            st.session_state[cache_key] = audio_path

    audio_path = st.session_state.get(cache_key)

    if audio_path and Path(audio_path).exists():
        with open(audio_path, "rb") as f:
            st.audio(f.read(), format="audio/mp3", autoplay=True)
    else:
        st.warning("⚠️ Audio generation failed. Please read the question above.")


# ============================================================================
# RECORDING SERVER
# ============================================================================

class RecordingServer:
    """
    Tiny HTTP server that receives recorded video blobs from the browser.
    Runs in a daemon thread — one server per Streamlit session.

    The browser MediaRecorder POSTs JSON: { "blob": "<base64>", "question_id": "Q1" }
    The server decodes and saves to recordings_dir/{question_id}.webm
    """

    def __init__(self, recordings_dir: str):
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.port           = self._free_port()
        self._received:     dict = {}   # question_id → file_path
        self._lock          = threading.Lock()
        self._start()
        logger.info(f"RecordingServer started on port {self.port}")

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            return s.getsockname()[1]

    def _start(self):
        received      = self._received
        lock          = self._lock
        recordings_dir = self.recordings_dir

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_OPTIONS(self):
                self.send_response(200)
                self._cors()
                self.end_headers()

            def do_POST(self):
                if self.path != "/upload":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", 0))
                body   = json.loads(self.rfile.read(length))
                qid    = body.get("question_id", "Q1")
                try:
                    blob_bytes = base64.b64decode(body["blob"])
                    out_path   = recordings_dir / f"{qid}.webm"
                    out_path.write_bytes(blob_bytes)
                    with lock:
                        received[qid] = str(out_path)
                    self.send_response(200)
                    self._cors()
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "ok"}).encode())
                except Exception as e:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(str(e).encode())

            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def log_message(self, *args):
                pass  # silence HTTP logs

        server = http.server.HTTPServer(("localhost", self.port), _Handler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.name = f"recording-server-{self.port}"
        t.start()

    def check_received(self, question_id: str) -> Optional[str]:
        """Returns file path if recording received for this question, else None."""
        with self._lock:
            return self._received.get(question_id)

    def wait_for_recording(self, question_id: str, timeout: float = 300) -> Optional[str]:
        """Block until recording is received or timeout. Not used in Streamlit directly."""
        start = time.time()
        while time.time() - start < timeout:
            result = self.check_received(question_id)
            if result:
                return result
            time.sleep(0.5)
        return None


def get_recording_server(recordings_dir: str) -> RecordingServer:
    """
    Get or create a RecordingServer stored in Streamlit session_state.
    Safe to call on every rerun — server only starts once.
    """
    key = "recording_server"
    if key not in st.session_state:
        st.session_state[key] = RecordingServer(recordings_dir)
    return st.session_state[key]


# ============================================================================
# RECORDER UI COMPONENT
# ============================================================================

_RECORDER_HTML = """
<style>
  .rec-container {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 18px;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #c9d1d9;
  }}
  video {{
    width: 100%;
    max-height: 260px;
    background: #000;
    border-radius: 6px;
    display: block;
    margin-bottom: 12px;
  }}
  .btn-row {{
    display: flex;
    gap: 10px;
    margin-top: 10px;
    flex-wrap: wrap;
  }}
  button {{
    padding: 8px 18px;
    border-radius: 6px;
    border: none;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    transition: opacity 0.2s;
  }}
  button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
  #startBtn  {{ background: #2ea44f; color: #fff; }}
  #stopBtn   {{ background: #f85149; color: #fff; }}
  #submitBtn {{ background: #58a6ff; color: #0d1117; }}
  #status    {{
    font-size: 13px;
    color: #8b949e;
    margin-top: 10px;
    min-height: 20px;
  }}
  .recording-indicator {{
    display: inline-block;
    width: 10px;
    height: 10px;
    background: #f85149;
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 1s infinite;
  }}
  @keyframes pulse {{
    0%, 100% {{ opacity: 1; }}
    50% {{ opacity: 0.2; }}
  }}
  .timer {{ font-size: 18px; font-weight: bold; color: #e3b341; }}
</style>

<div class="rec-container">
  <video id="preview" autoplay muted playsinline></video>
  <video id="playback" controls style="display:none;"></video>

  <div class="btn-row">
    <button id="startBtn"  onclick="startRecording()">🎥 Start Recording</button>
    <button id="stopBtn"   onclick="stopRecording()"  disabled>⏹ Stop</button>
    <button id="submitBtn" onclick="submitRecording()" disabled>✅ Submit Answer</button>
  </div>

  <div id="status">Ready — click Start Recording when you are ready to answer.</div>
  <div class="timer" id="timer"></div>
</div>

<script>
  const SERVER_PORT  = {port};
  const QUESTION_ID  = "{question_id}";
  const TIME_LIMIT_S = {time_limit};

  let mediaRecorder, chunks = [], stream, timerInterval, elapsed = 0;
  const preview   = document.getElementById('preview');
  const playback  = document.getElementById('playback');
  const startBtn  = document.getElementById('startBtn');
  const stopBtn   = document.getElementById('stopBtn');
  const submitBtn = document.getElementById('submitBtn');
  const status    = document.getElementById('status');
  const timerEl   = document.getElementById('timer');

  // Auto-start camera preview
  navigator.mediaDevices.getUserMedia({{ video: true, audio: true }})
    .then(s => {{ stream = s; preview.srcObject = s; }})
    .catch(e => {{ status.textContent = '⚠️ Camera/mic access denied: ' + e.message; }});

  function startRecording() {{
    if (!stream) {{ status.textContent = '⚠️ Camera not ready.'; return; }}
    chunks = []; elapsed = 0;
    const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus')
      ? 'video/webm;codecs=vp9,opus' : 'video/webm';
    mediaRecorder = new MediaRecorder(stream, {{ mimeType }});
    mediaRecorder.ondataavailable = e => {{ if (e.data.size > 0) chunks.push(e.data); }};
    mediaRecorder.onstop = onStop;
    mediaRecorder.start(1000);

    startBtn.disabled = true;
    stopBtn.disabled  = false;
    preview.style.display   = 'block';
    playback.style.display  = 'none';
    status.innerHTML = '<span class="recording-indicator"></span>Recording...';

    timerInterval = setInterval(() => {{
      elapsed++;
      const remaining = TIME_LIMIT_S - elapsed;
      timerEl.textContent = formatTime(elapsed) +
        (remaining <= 30 ? ` (${remaining}s left)` : '');
      if (elapsed >= TIME_LIMIT_S) stopRecording();
    }}, 1000);
  }}

  function stopRecording() {{
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {{
      mediaRecorder.stop();
    }}
    clearInterval(timerInterval);
    stopBtn.disabled = true;
    status.textContent = 'Processing recording...';
  }}

  function onStop() {{
    const blob = new Blob(chunks, {{ type: 'video/webm' }});
    const url  = URL.createObjectURL(blob);
    playback.src     = url;
    playback.style.display  = 'block';
    preview.style.display   = 'none';
    submitBtn.disabled = false;
    status.textContent = `✓ Recording complete (${formatTime(elapsed)}). Preview above. Click Submit when satisfied.`;
    timerEl.textContent = '';
  }}

  function submitRecording() {{
    status.textContent = '⏳ Uploading recording to server...';
    submitBtn.disabled = true;

    const blob = new Blob(chunks, {{ type: 'video/webm' }});
    const reader = new FileReader();
    reader.onloadend = () => {{
      const base64 = reader.result.split(',')[1];
      fetch(`http://localhost:${{SERVER_PORT}}/upload`, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ blob: base64, question_id: QUESTION_ID }})
      }})
      .then(r => r.json())
      .then(data => {{
        if (data.status === 'ok') {{
          status.innerHTML = '✅ <strong>Recording submitted!</strong> Click "I am done" in the panel above.';
        }} else {{
          status.textContent = '⚠️ Upload failed: ' + JSON.stringify(data);
          submitBtn.disabled = false;
        }}
      }})
      .catch(e => {{
        status.textContent = '⚠️ Upload error: ' + e.message;
        submitBtn.disabled = false;
      }});
    }};
    reader.readAsDataURL(blob);
  }}

  function formatTime(s) {{
    const m = Math.floor(s / 60), sec = s % 60;
    return `${{String(m).padStart(2,'0')}}:${{String(sec).padStart(2,'0')}}`;
  }}
</script>
"""


def render_recorder(
    question_id: str,
    time_limit_seconds: int,
    server_port: int,
    height: int = 480,
) -> None:
    """
    Render the HTML5 MediaRecorder component in Streamlit.

    Args:
        question_id:         e.g. "Q1" — used when POSTing to server
        time_limit_seconds:  auto-stops recording at this duration
        server_port:         RecordingServer port to POST to
        height:              component height in pixels
    """
    html = _RECORDER_HTML.format(
        port=server_port,
        question_id=question_id,
        time_limit=time_limit_seconds,
    )
    components.html(html, height=height, scrolling=False)