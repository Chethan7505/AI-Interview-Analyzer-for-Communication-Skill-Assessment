"""
recorder.py — Video Recorder Component + TTS
=============================================
Recording strategy:
  - The recorder HTML is served via a local HTTP server on a random port
  - Streamlit embeds it via st.components.v1.iframe() with allow="camera; microphone"  
  - This bypasses the iframe permission block that affects components.html
  - Recordings are POSTed as base64 to a separate /upload endpoint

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
# COMBINED SERVER — serves recorder HTML page + handles uploads
# ============================================================================

_RECORDER_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Interview Recorder</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #0d1117;
    color: #c9d1d9;
    padding: 16px;
  }}
  video {{
    width: 100%;
    max-height: 240px;
    background: #161b22;
    border-radius: 8px;
    display: block;
    margin-bottom: 12px;
    border: 1px solid #30363d;
  }}
  .btn-row {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  button {{
    padding: 10px 20px;
    border-radius: 6px;
    border: none;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    flex: 1;
    min-width: 120px;
  }}
  button:disabled {{ opacity: 0.35; cursor: not-allowed; }}
  #startBtn  {{ background: #2ea44f; color: #fff; }}
  #stopBtn   {{ background: #e3b341; color: #0d1117; }}
  #status    {{
    font-size: 13px;
    color: #8b949e;
    padding: 8px 12px;
    background: #161b22;
    border-radius: 6px;
    border: 1px solid #30363d;
    min-height: 40px;
    margin-bottom: 8px;
  }}
  .timer {{
    font-size: 22px;
    font-weight: bold;
    color: #e3b341;
    text-align: center;
    margin: 8px 0;
    font-variant-numeric: tabular-nums;
  }}
  .dot {{
    display: inline-block;
    width: 10px; height: 10px;
    background: #f85149;
    border-radius: 50%;
    margin-right: 6px;
    animation: blink 1s infinite;
  }}
  @keyframes blink {{ 0%,100%{{opacity:1}} 50%{{opacity:0.2}} }}
  .perm-warn {{
    background: #161b22;
    border: 1px solid #f85149;
    border-radius: 6px;
    padding: 12px;
    font-size: 13px;
    color: #f85149;
    display: none;
  }}
</style>
</head>
<body>

<video id="preview" autoplay muted playsinline></video>
<video id="playback" controls style="display:none"></video>
<div class="perm-warn" id="permWarn">
  ⚠️ Camera or microphone access was denied.<br>
  Please click the camera icon in your browser's address bar and allow access, then refresh this page.
</div>
<div class="timer" id="timer">00:00</div>
<div id="status">Requesting camera access...</div>

<div class="btn-row">
  <button id="startBtn" onclick="startRec()" disabled>🔴 Start Recording</button>
  <button id="stopBtn"  onclick="stopRec()"  disabled>⏹ Stop & Submit</button>
</div>

<script>
const PORT     = {PORT};
const QID      = "{QID}";
const LIMIT    = {LIMIT};

let mr, chunks=[], stream, timerInt, elapsed=0, submitting=false;
const preview  = document.getElementById('preview');
const playback = document.getElementById('playback');
const startBtn = document.getElementById('startBtn');
const stopBtn  = document.getElementById('stopBtn');
const statusEl = document.getElementById('status');
const timerEl  = document.getElementById('timer');
const permWarn = document.getElementById('permWarn');

// Request camera + mic immediately on page load
(async () => {{
  try {{
    stream = await navigator.mediaDevices.getUserMedia({{video:true, audio:true}});
    preview.srcObject = stream;
    startBtn.disabled = false;
    statusEl.textContent = '✓ Camera ready. Press Start Recording when ready.';
  }} catch(e) {{
    permWarn.style.display = 'block';
    statusEl.textContent   = 'Camera access required. See warning above.';
    console.error('getUserMedia error:', e);
  }}
}})();

function fmt(s) {{
  return String(Math.floor(s/60)).padStart(2,'0') + ':' + String(s%60).padStart(2,'0');
}}

function startRec() {{
  if (!stream) return;
  chunks=[]; elapsed=0;
  const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus')
    ? 'video/webm;codecs=vp9,opus' : 'video/webm';
  mr = new MediaRecorder(stream, {{mimeType: mime}});
  mr.ondataavailable = e => {{ if(e.data.size>0) chunks.push(e.data); }};
  mr.onstop = onStop;
  mr.start(1000);

  startBtn.disabled = true;
  stopBtn.disabled  = false;
  playback.style.display = 'none';
  preview.style.display  = 'block';
  statusEl.innerHTML = '<span class="dot"></span>Recording... Press Stop when done.';

  timerInt = setInterval(() => {{
    elapsed++;
    timerEl.textContent = fmt(elapsed);
    if (elapsed >= LIMIT) stopRec();
  }}, 1000);
}}

function stopRec() {{
  if (mr && mr.state !== 'inactive') mr.stop();
  clearInterval(timerInt);
  stopBtn.disabled = true;
  statusEl.textContent = 'Processing...';
}}

function onStop() {{
  const blob = new Blob(chunks, {{type:'video/webm'}});
  const url  = URL.createObjectURL(blob);
  playback.src          = url;
  playback.style.display = 'block';
  preview.style.display  = 'none';
  statusEl.textContent  = '✓ Recording done (' + fmt(elapsed) + '). Uploading...';
  upload(blob);
}}

function upload(blob) {{
  if (submitting) return;
  submitting = true;
  const reader = new FileReader();
  reader.onloadend = () => {{
    const b64 = reader.result.split(',')[1];
    fetch('http://localhost:' + PORT + '/upload', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{blob: b64, question_id: QID}})
    }})
    .then(r => r.json())
    .then(d => {{
      if (d.status === 'ok') {{
        statusEl.innerHTML = '✅ <strong>Answer submitted.</strong> The next question will appear shortly.';
        startBtn.disabled = true;
      }} else {{
        statusEl.textContent = '⚠️ Upload failed: ' + JSON.stringify(d);
        submitting = false;
      }}
    }})
    .catch(e => {{
      statusEl.textContent = '⚠️ Error: ' + e.message;
      submitting = false;
    }});
  }};
  reader.readAsDataURL(blob);
}}
</script>
</body>
</html>
"""


class InterviewServer:
    """
    Serves the recorder HTML page on GET /
    Accepts video blobs on POST /upload
    One server per session — reused across questions.
    """

    def __init__(self, recordings_dir: str):
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.port      = self._free_port()
        self._received = {}   # qid → file_path
        self._lock     = threading.Lock()
        self._start_server()
        logger.info(f"InterviewServer on port {self.port}")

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
                # Parse qid and time_limit from URL params
                from urllib.parse import urlparse, parse_qs
                parsed = urlparse(self.path)
                params = parse_qs(parsed.query)
                qid    = params.get("qid",   ["Q1"])[0]
                limit  = params.get("limit", ["180"])[0]

                page = _RECORDER_PAGE.replace("{PORT}", str(port)) \
                                     .replace("{QID}",  qid) \
                                     .replace("{LIMIT}", limit)

                self.send_response(200)
                self.send_header("Content-Type",   "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page.encode())))
                # Allow embedding from any origin (Streamlit iframe)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(page.encode())

            def do_POST(self):
                if self.path != "/upload":
                    self.send_response(404); self.end_headers(); return
                length = int(self.headers.get("Content-Length", 0))
                body   = json.loads(self.rfile.read(length))
                qid    = body.get("question_id", "Q1")
                try:
                    blob  = base64.b64decode(body["blob"])
                    fpath = recordings_dir / f"{qid}.webm"
                    fpath.write_bytes(blob)
                    with lock:
                        received[qid] = str(fpath)
                    self._ok({"status": "ok", "path": str(fpath)})
                except Exception as e:
                    self.send_response(500); self.end_headers()
                    self.wfile.write(str(e).encode())

            def do_OPTIONS(self):
                self.send_response(200)
                self._cors(); self.end_headers()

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

            def log_message(self, *_): pass

        srv = http.server.HTTPServer(("localhost", self.port), Handler)
        t   = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

    def check_received(self, qid: str) -> Optional[str]:
        with self._lock:
            return self._received.get(qid)

    def clear(self, qid: str):
        with self._lock:
            self._received.pop(qid, None)


def get_interview_server(recordings_dir: str) -> "InterviewServer":
    key = "interview_server"
    if key not in st.session_state:
        st.session_state[key] = InterviewServer(recordings_dir)
    return st.session_state[key]


def render_recorder(question_id: str, time_limit_seconds: int, server: "InterviewServer",
                    height: int = 420) -> None:
    """
    Embed the recorder page via iframe with camera/microphone permissions.
    Uses st.components.v1.iframe which supports the allow attribute.
    """
    url = f"http://localhost:{server.port}/?qid={question_id}&limit={time_limit_seconds}"
    # iframe with explicit camera + microphone permission
    components.iframe(url, height=height, scrolling=False)