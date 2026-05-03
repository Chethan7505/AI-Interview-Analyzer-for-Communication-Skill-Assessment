"""
recorder.py — Video Recorder Component + TTS
=============================================
Recording strategy:
  - InterviewServer serves the recorder HTML on a random localhost port
  - render_recorder() shows a link that opens the recorder in a NEW TAB
  - New tab has full camera/microphone permission (no iframe restrictions)
  - Recording starts automatically after camera initialises (autostart=1)
  - Completed recordings are POSTed as base64 to /upload endpoint
  - Streamlit polls server.check_received(qid) every 3s to detect submission

TTS: edge-tts → en-US-JennyNeural
"""

import asyncio
import base64
import http.server
import json
import socket
import sys
import tempfile
import threading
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
        logger.warning(f"TTS failed: {e}")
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
        st.caption("⚠️ Audio unavailable — please read the question above.")


# ============================================================================
# RECORDER HTML PAGE
# Placeholders replaced at request time: {PORT} {QID} {LIMIT} {AUTOSTART}
# ============================================================================

_RECORDER_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Interview Recorder</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #0d1117;
    color: #c9d1d9;
    padding: 20px;
    max-width: 640px;
    margin: 0 auto;
  }
  h2 { color: #58a6ff; font-size: 16px; margin-bottom: 14px; font-weight: 600; }
  video {
    width: 100%; max-height: 280px; background: #161b22;
    border-radius: 10px; display: block; margin-bottom: 14px;
    border: 1px solid #30363d;
  }
  .timer {
    font-size: 28px; font-weight: bold; color: #e3b341;
    text-align: center; margin: 10px 0;
    font-variant-numeric: tabular-nums; letter-spacing: 2px;
  }
  #status {
    font-size: 13px; color: #8b949e; padding: 10px 14px;
    background: #161b22; border-radius: 8px; border: 1px solid #30363d;
    min-height: 42px; margin-bottom: 12px; line-height: 1.5;
  }
  .btn-row { display: flex; gap: 10px; margin-bottom: 12px; }
  button {
    padding: 12px 20px; border-radius: 8px; border: none;
    cursor: pointer; font-size: 14px; font-weight: 700; flex: 1;
  }
  button:disabled { opacity: 0.30; cursor: not-allowed; }
  #stopBtn  { background: #e3b341; color: #0d1117; }
  #retryBtn { background: #30363d; color: #c9d1d9; display: none; }
  .dot {
    display: inline-block; width: 10px; height: 10px;
    background: #f85149; border-radius: 50%; margin-right: 6px;
    animation: blink 1s infinite;
  }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }
  .perm-warn {
    background: #161b22; border: 1px solid #f85149; border-radius: 8px;
    padding: 14px; font-size: 13px; color: #f85149; line-height: 1.6;
    display: none; margin-bottom: 12px;
  }
  .success-box {
    background: #0d2119; border: 1px solid #3fb950; border-radius: 8px;
    padding: 16px; font-size: 14px; color: #3fb950; text-align: center;
    display: none; margin-top: 12px;
  }
</style>
</head>
<body>

<h2>Interview Recorder — __QID__</h2>

<video id="preview" autoplay muted playsinline></video>
<video id="playback" controls style="display:none; margin-bottom:12px;"></video>

<div class="perm-warn" id="permWarn">
  Camera or microphone access was denied.<br><br>
  To fix: click the camera icon in your browser address bar,
  select Allow, then refresh this page.
</div>

<div class="timer" id="timer">00:00</div>
<div id="status">Initialising camera...</div>

<div class="btn-row">
  <button id="stopBtn"  onclick="stopRec()"    disabled>Stop &amp; Submit</button>
  <button id="retryBtn" onclick="retryUpload()">Retry Upload</button>
</div>

<div class="success-box" id="successBox">
  Answer submitted successfully!<br>
  <span style="font-size:12px; color:#8b949e; margin-top:6px; display:block;">
    Return to the interview tab. Next question appears automatically.
  </span>
</div>

<script>
var PORT      = __PORT__;
var QID       = "__QID__";
var LIMIT     = __LIMIT__;
var AUTOSTART = __AUTOSTART__;

var mr, chunks = [], stream, timerInt, elapsed = 0;
var submitting = false, lastBlob = null;

var preview    = document.getElementById('preview');
var playback   = document.getElementById('playback');
var stopBtn    = document.getElementById('stopBtn');
var retryBtn   = document.getElementById('retryBtn');
var statusEl   = document.getElementById('status');
var timerEl    = document.getElementById('timer');
var permWarn   = document.getElementById('permWarn');
var successBox = document.getElementById('successBox');

function initCamera() {
  navigator.mediaDevices.getUserMedia({video: true, audio: true})
    .then(function(s) {
      stream = s;
      preview.srcObject = stream;
      if (AUTOSTART) {
        statusEl.textContent = 'Camera ready — recording starts in 1 second...';
        setTimeout(startRec, 1000);
      } else {
        statusEl.textContent = 'Camera ready.';
      }
    })
    .catch(function(e) {
      permWarn.style.display = 'block';
      statusEl.textContent   = 'Camera access required. See instructions above.';
      console.error('getUserMedia error:', e);
    });
}

function fmt(s) {
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}

function startRec() {
  if (!stream) return;
  chunks = []; elapsed = 0; submitting = false; lastBlob = null;

  var mime = (typeof MediaRecorder !== 'undefined' &&
              MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus'))
    ? 'video/webm;codecs=vp9,opus' : 'video/webm';

  mr = new MediaRecorder(stream, {mimeType: mime});
  mr.ondataavailable = function(e) { if (e.data.size > 0) chunks.push(e.data); };
  mr.onstop = onStop;
  mr.start(1000);

  stopBtn.disabled         = false;
  playback.style.display   = 'none';
  preview.style.display    = 'block';
  retryBtn.style.display   = 'none';
  successBox.style.display = 'none';
  statusEl.innerHTML       = '<span class="dot"></span>Recording in progress...';

  timerInt = setInterval(function() {
    elapsed++;
    timerEl.textContent = fmt(elapsed);
    if (elapsed >= LIMIT) stopRec();
  }, 1000);
}

function stopRec() {
  if (mr && mr.state !== 'inactive') mr.stop();
  clearInterval(timerInt);
  stopBtn.disabled     = true;
  statusEl.textContent = 'Processing recording...';
}

function onStop() {
  lastBlob = new Blob(chunks, {type: 'video/webm'});
  var url  = URL.createObjectURL(lastBlob);
  playback.src           = url;
  playback.style.display = 'block';
  preview.style.display  = 'none';
  statusEl.textContent   = 'Recording done (' + fmt(elapsed) + '). Uploading...';
  upload(lastBlob);
}

function upload(blob) {
  if (submitting) return;
  submitting = true;
  retryBtn.style.display = 'none';

  var reader = new FileReader();
  reader.onloadend = function() {
    var b64 = reader.result.split(',')[1];
    fetch('http://localhost:' + PORT + '/upload', {
      method:  'POST',
      headers: {'Content-Type': 'application/json'},
      body:    JSON.stringify({blob: b64, question_id: QID})
    })
    .then(function(r) { return r.json(); })
    .then(function(d) {
      if (d.status === 'ok') {
        statusEl.textContent     = '';
        successBox.style.display = 'block';
      } else {
        statusEl.textContent   = 'Upload failed: ' + JSON.stringify(d);
        retryBtn.style.display = 'inline-block';
        submitting = false;
      }
    })
    .catch(function(e) {
      statusEl.textContent   = 'Network error: ' + e.message + '. Click Retry.';
      retryBtn.style.display = 'inline-block';
      submitting = false;
    });
  };
  reader.readAsDataURL(blob);
}

function retryUpload() {
  if (lastBlob) {
    submitting = false;
    statusEl.textContent = 'Retrying upload...';
    upload(lastBlob);
  }
}

// Start on load
initCamera();
</script>
</body>
</html>
"""


# ============================================================================
# INTERVIEW SERVER
# ============================================================================

class InterviewServer:
    """
    Serves recorder HTML on GET /?qid=X&limit=Y&autostart=1
    Accepts video blobs on POST /upload
    One instance per session — stored in st.session_state.
    """

    def __init__(self, recordings_dir: str):
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.port      = self._free_port()
        self._received = {}
        self._lock     = threading.Lock()
        self._start_server()
        logger.info(f"InterviewServer started on port {self.port}")

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            return s.getsockname()[1]

    def _start_server(self):
        received       = self._received
        lock           = self._lock
        recordings_dir = self.recordings_dir
        port           = self.port

        class Handler(http.server.BaseHTTPRequestHandler):

            def do_GET(self):
                from urllib.parse import urlparse, parse_qs
                parsed    = urlparse(self.path)
                params    = parse_qs(parsed.query)
                qid       = params.get("qid",       ["Q1"])[0]
                limit     = params.get("limit",     ["180"])[0]
                autostart = params.get("autostart", ["1"])[0]

                page = (
                    _RECORDER_PAGE
                    .replace("__PORT__",      str(port))
                    .replace("__QID__",       qid)
                    .replace("__LIMIT__",     limit)
                    .replace("__AUTOSTART__", autostart)
                )

                encoded = page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type",   "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Permissions-Policy", "camera=*, microphone=*")
                self.end_headers()
                self.wfile.write(encoded)

            def do_POST(self):
                if self.path != "/upload":
                    self.send_response(404)
                    self.end_headers()
                    return

                length = int(self.headers.get("Content-Length", 0))
                body   = json.loads(self.rfile.read(length))
                qid    = body.get("question_id", "Q1")

                try:
                    blob  = base64.b64decode(body["blob"])
                    fpath = recordings_dir / f"{qid}.webm"
                    fpath.write_bytes(blob)
                    with lock:
                        received[qid] = str(fpath)
                    logger.info(f"Recording saved: {fpath}  ({len(blob)/1024:.1f} KB)")
                    self._ok({"status": "ok", "path": str(fpath)})
                except Exception as e:
                    logger.error(f"Upload failed for {qid}: {e}")
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(str(e).encode())

            def do_OPTIONS(self):
                self.send_response(200)
                self._cors()
                self.end_headers()

            def _ok(self, data: dict):
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type",   "application/json")
                self.send_header("Content-Length", str(len(body)))
                self._cors()
                self.end_headers()
                self.wfile.write(body)

            def _cors(self):
                self.send_header("Access-Control-Allow-Origin",  "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def log_message(self, *_):
                pass  # Suppress request logs

        srv = http.server.HTTPServer(("localhost", self.port), Handler)
        t   = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

    def check_received(self, qid: str) -> Optional[str]:
        with self._lock:
            return self._received.get(qid)

    def clear(self, qid: str):
        with self._lock:
            self._received.pop(qid, None)


# ============================================================================
# STREAMLIT HELPERS
# ============================================================================

def get_interview_server(recordings_dir: str) -> InterviewServer:
    """Singleton — one server per Streamlit session."""
    key = "interview_server"
    if key not in st.session_state:
        st.session_state[key] = InterviewServer(recordings_dir)
    return st.session_state[key]


def render_recorder(
    question_id: str,
    time_limit_seconds: int,
    server: "InterviewServer",
    height: int = 420,
) -> None:
    """
    Opens the recorder in a new tab using st.link_button (rendered in main
    Streamlit DOM, not inside a sandboxed iframe — so camera permission works).
    """
    url = (
        f"http://localhost:{server.port}/"
        f"?qid={question_id}&limit={time_limit_seconds}&autostart=1"
    )

    st.markdown(
        """
        <div style="background:#161b22; border:1px solid #30363d;
             border-radius:10px; padding:20px; margin:12px 0;">
        """,
        unsafe_allow_html=True,
    )

    st.link_button(
        "🎥 Open Recorder (New Tab)",
        url,
        type="primary",
        use_container_width=True,
    )

    st.markdown(
        """
        <p style="color:#8b949e; font-size:13px; margin:10px 0 0 0;
             text-align:center; line-height:1.6;">
            A new tab opens. Allow camera &amp; microphone when prompted.<br>
            Recording starts automatically. Return here after submitting —
            this page checks every 3 seconds.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )