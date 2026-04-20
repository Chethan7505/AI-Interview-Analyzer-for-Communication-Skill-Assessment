"""
src/video_pipeline.py
─────────────────────
Phase 3: Video Analysis Pipeline

Architecture: Class-based (VideoPipeline)

Modules:
    A. Head Pose Estimation    — yaw/pitch/roll via solvePnP
    B. Blink Detection         — Eye Aspect Ratio (EAR) state machine
    C. Gaze Direction Proxy    — Iris position within eye corners
    D. Facial Geometry         — Smile proxy, mouth openness, brow raise
    E. Head Nod Detection      — Pitch valley detection via find_peaks

Key design decisions preserved from original:
    - focal_length = max(frame_w, frame_h): fixes portrait video pitch bias
    - Normalized head pose scoring: scores relative to video's own baseline,
      not absolute angles — compensates for camera placement angle
    - Mouth excluded from expression stability: mouth moves from speech,
      not nerves — excluding prevents false low-stability scores for speakers
    - refine_landmarks=True: mandatory for iris landmarks 468–477
    - No FER/emotion library: rejected (FER2013 ~60% accuracy, dead library,
      useless labels for interview context). Geometric proxies only.

Entry point (CLI):
    python src/video_pipeline.py --video assets/sample_interview5.mp4

Entry point (from other modules):
    from src.video_pipeline import VideoPipeline
    results = VideoPipeline(video_path="...", output_dir="output/video").run()
"""

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import mediapipe as mp
import numpy as np
from scipy.signal import find_peaks

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.settings import (
    FRAME_SKIP,
    EAR_THRESHOLD,
    EAR_CONSEC_FRAMES,
    BLINK_NORMAL_LOW,
    BLINK_NORMAL_HIGH,
    YAW_THRESHOLD,
    PITCH_THRESHOLD,
    HEAD_POSE_FWD_WEIGHT,
    HEAD_POSE_MOVEMENT_WEIGHT,
    HEAD_MOVEMENT_MAX_STD,
    GAZE_CENTER_LOW,
    GAZE_CENTER_HIGH,
    SMILE_THRESHOLD,
    EXPR_STABILITY_MAX_STD,
    NOD_SMOOTH_WINDOW,
    NOD_MIN_DISTANCE,
    NOD_MIN_PROMINENCE,
    VIDEO_OUTPUT_DIR,
    LOGS_DIR,
)
from src.utils.logger import get_logger
from src.utils.file_utils import ensure_dir, save_json, assert_file_exists


# ─────────────────────────────────────────────────────────────────────────────
# LANDMARK INDEX CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe FaceMesh: 468 face landmarks + 10 iris (with refine_landmarks=True)
#   x, y: normalized 0.0–1.0 (multiply by frame dimensions for pixels)
#   z: depth relative to nose tip (negative = farther back)
#
# Iris landmarks 468–477 require refine_landmarks=True.
# Without it, these indices do not exist → KeyError.

# 6 stable anatomical points for solvePnP head pose
# Order MUST match MODEL_POINTS_3D below exactly
HEAD_POSE_IDS  = [4, 152, 263, 33, 287, 57]
#                  │   │    │    │   │    └── Right mouth corner
#                  │   │    │    │   └─────── Left mouth corner
#                  │   │    │    └─────────── Right eye outer
#                  │   │    └──────────────── Left eye outer
#                  │   └───────────────────── Chin
#                  └───────────────────────── Nose tip

# EAR: 6 points per eye
# Order: [outer, upper-outer, upper-inner, inner, lower-inner, lower-outer]
LEFT_EYE_IDS   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDS  = [33,  160, 158, 133, 153, 144]

# Iris centers (require refine_landmarks=True)
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER  = 473

# Eye corners for gaze ratio
R_EYE_OUTER = 33;  R_EYE_INNER = 133
L_EYE_INNER = 362; L_EYE_OUTER = 263

# Facial geometry landmarks
MOUTH_LEFT  = 61;  MOUTH_RIGHT = 291
UPPER_LIP_C = 13;  LOWER_LIP_C = 14
L_BROW_MID  = 282; R_BROW_MID  = 52
L_EYE_TOP   = 386; R_EYE_TOP   = 159
NOSE_TIP_ID = 4;   CHIN_ID     = 152

# ─────────────────────────────────────────────────────────────────────────────
# GENERIC 3D FACE MODEL (millimeters)
# ─────────────────────────────────────────────────────────────────────────────
# solvePnP needs a known 3D reference shape to reverse-engineer 3D rotation
# from 2D image points. This is a standard generic human face model.
# NOT your exact face — relative positions of landmarks are what matters.
# Points MUST match HEAD_POSE_IDS in exact order.
MODEL_POINTS_3D = np.array([
    ( 0.0,    0.0,    0.0  ),   # Nose tip        (landmark 4)
    ( 0.0,  -63.6,  -12.5 ),   # Chin            (landmark 152)
    (-43.3,  32.7,  -26.0 ),   # Left eye outer  (landmark 263)
    ( 43.3,  32.7,  -26.0 ),   # Right eye outer (landmark 33)
    (-28.9, -28.9,  -24.1 ),   # Left mouth      (landmark 287)
    ( 28.9, -28.9,  -24.1 ),   # Right mouth     (landmark 57)
], dtype=np.float64)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED LANDMARK HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _lm_to_px(landmark, idx: int, frame_w: int, frame_h: int) -> np.ndarray:
    """
    Convert a single MediaPipe normalized landmark to pixel coordinates.

    Why a module-level function (not repeated inside each module):
        The to_px logic is identical across estimate_head_pose, compute_ear,
        compute_gaze_ratio, and compute_facial_geometry. Defining it once
        removes 4 copies of the same code and ensures consistent behavior.

    Parameters:
        landmark : MediaPipe landmark list (results.multi_face_landmarks[0].landmark)
        idx      : Landmark index (0–477 with refine_landmarks=True)
        frame_w  : Frame width in pixels
        frame_h  : Frame height in pixels

    Returns:
        np.ndarray shape (2,) — [x_px, y_px]
    """
    lm = landmark[idx]
    return np.array([lm.x * frame_w, lm.y * frame_h], dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE A: HEAD POSE ESTIMATION
# ─────────────────────────────────────────────────────────────────────────────

def estimate_head_pose(
    landmark, frame_w: int, frame_h: int,
    camera_matrix: np.ndarray, dist_coeffs: np.ndarray
):
    """
    Estimate head rotation (yaw, pitch, roll) in degrees via solvePnP.

    Process:
        1. Extract 6 landmark pixel coordinates from MediaPipe
        2. cv2.solvePnP → rotation vector (Rodrigues format)
        3. cv2.Rodrigues → rotation matrix (3×3)
        4. cv2.RQDecomp3x3 → Euler angles in degrees

    Camera matrix uses focal_length = max(frame_w, frame_h).
    Reason: max() handles both portrait (tall) and landscape (wide) videos.
    Using frame_w alone on portrait video creates severe pitch bias.

    Honest limitation:
        Uses a generic 3D face model — not calibrated to the subject's face.
        Rotation estimates are relative, not absolutely accurate.
        Normalized scoring (in VideoPipeline._compute_scores) compensates
        for systematic camera placement angle bias.

    Returns:
        (yaw, pitch, roll) in degrees, or (None, None, None) on failure.
    """
    image_pts_2d = np.array(
        [_lm_to_px(landmark, idx, frame_w, frame_h) for idx in HEAD_POSE_IDS],
        dtype=np.float64
    )

    success, rotation_vec, _ = cv2.solvePnP(
        MODEL_POINTS_3D, image_pts_2d,
        camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None, None, None

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)

    # RQDecomp3x3 returns: angles[0]=pitch, angles[1]=yaw, angles[2]=roll
    return float(angles[1]), float(angles[0]), float(angles[2])


# ─────────────────────────────────────────────────────────────────────────────
# MODULE B: EYE ASPECT RATIO (EAR) — BLINK DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def compute_ear(landmark, eye_ids: list, frame_w: int, frame_h: int) -> float:
    """
    Compute Eye Aspect Ratio for one eye.
    Formula from Soukupova & Cech (2016): Real-Time Eye Blink Detection.

            ||P2-P6|| + ||P3-P5||
    EAR = ─────────────────────────
                  2 * ||P1-P4||

    eye_ids order: [outer, upper-outer, upper-inner, inner, lower-inner, lower-outer]

    Open eye: EAR ≈ 0.25–0.35
    Blink:    EAR drops to ≈ 0.05–0.15
    Threshold (EAR_THRESHOLD = 0.22): safe midpoint for most face types.

    1e-6 in denominator: prevents ZeroDivisionError if eye is fully occluded.
    """
    pts = [_lm_to_px(landmark, i, frame_w, frame_h) for i in eye_ids]
    p1, p2, p3, p4, p5, p6 = pts

    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)

    return float((vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6))


# ─────────────────────────────────────────────────────────────────────────────
# MODULE C: GAZE DIRECTION PROXY
# ─────────────────────────────────────────────────────────────────────────────

def compute_gaze_ratio(landmark, frame_w: int, frame_h: int):
    """
    Estimate gaze direction by measuring iris position within eye corners.

    HONEST LIMITATION (documented here and in JSON output):
        This is NOT 3D gaze tracking.
        True gaze tracking requires corneal reflection (Purkinje image)
        analysis or a calibrated IR eye tracker (Tobii, etc.).
        This measures where the iris CENTER sits within the eye socket.

    WHY IT'S STILL USEFUL:
        In an interview context, "looking at camera" ≈ "eye contact."
        Centered iris ratio ≈ looking at camera.
        Consistently shifted ratio ≈ looking at notes or screen edge.
        This proxy is sufficient for interview assessment purposes.

    Ratio:
        0.0 = iris at outer corner (looking inward/toward nose)
        0.5 = iris centered (looking straight = at camera)
        1.0 = iris at inner corner (looking outward)

    Returns:
        (avg_ratio: float, direction: str)
        direction: "center" | "left" | "right"
    """
    r_iris  = _lm_to_px(landmark, RIGHT_IRIS_CENTER, frame_w, frame_h)
    r_outer = _lm_to_px(landmark, R_EYE_OUTER, frame_w, frame_h)
    r_inner = _lm_to_px(landmark, R_EYE_INNER, frame_w, frame_h)
    r_ratio = (r_iris[0] - r_outer[0]) / (r_inner[0] - r_outer[0] + 1e-6)

    l_iris  = _lm_to_px(landmark, LEFT_IRIS_CENTER, frame_w, frame_h)
    l_inner = _lm_to_px(landmark, L_EYE_INNER, frame_w, frame_h)
    l_outer = _lm_to_px(landmark, L_EYE_OUTER, frame_w, frame_h)
    l_ratio = (l_iris[0] - l_inner[0]) / (l_outer[0] - l_inner[0] + 1e-6)

    avg_ratio = float(np.clip((r_ratio + l_ratio) / 2.0, 0.0, 1.0))

    if avg_ratio < GAZE_CENTER_LOW:
        direction = "left"
    elif avg_ratio > GAZE_CENTER_HIGH:
        direction = "right"
    else:
        direction = "center"

    return avg_ratio, direction


# ─────────────────────────────────────────────────────────────────────────────
# MODULE D: FACIAL GEOMETRY — EXPRESSION STABILITY PROXY
# ─────────────────────────────────────────────────────────────────────────────

def compute_facial_geometry(landmark, frame_w: int, frame_h: int) -> dict:
    """
    Measure smile proxy, mouth openness, and eyebrow raise via landmark distances.

    Why geometry instead of FER (deep learning emotion classifier):
        - FER2013 dataset accuracy: ~60–65% in real conditions
        - FER library: unmaintained, Python 3.10+ incompatible
        - "Angry/happy/sad" labels add no value for interview assessment
        - These geometric signals ARE measurable, explainable, reproducible

    Metrics:
        mouth_openness: height/width ratio — how open the mouth is (speech activity)
        smile_score: mouth corners vs lip center y-position (smile-like expression)
        brow_raise: eyebrow-to-eyelid distance normalized by face height

    Expression stability (computed in _compute_scores, not here):
        Std deviation of smile + brow scores over time.
        LOW std = consistent, composed expression (professional).
        HIGH std = erratic expression (nervous or exaggerated).
        IMPORTANT: mouth_openness EXCLUDED from stability —
            mouth moves because of speech, not nervousness.
            Including it would unfairly penalize talkative candidates.
    """
    m_left  = _lm_to_px(landmark, MOUTH_LEFT,  frame_w, frame_h)
    m_right = _lm_to_px(landmark, MOUTH_RIGHT, frame_w, frame_h)
    u_lip   = _lm_to_px(landmark, UPPER_LIP_C, frame_w, frame_h)
    l_lip   = _lm_to_px(landmark, LOWER_LIP_C, frame_w, frame_h)

    mouth_width    = np.linalg.norm(m_right - m_left) + 1e-6
    mouth_openness = float(np.linalg.norm(l_lip - u_lip) / mouth_width)

    # Smile proxy: mouth corners raised above lip center line
    # In image coords: y=0 is TOP. Smaller y = higher on screen.
    # When smiling: corners rise → corner_y < lip_center_y → positive score
    mouth_center_y = float((m_left[1] + m_right[1]) / 2.0)
    lip_center_y   = float((u_lip[1] + l_lip[1]) / 2.0)
    smile_score    = float((lip_center_y - mouth_center_y) / mouth_width)

    # Brow raise: eyebrow distance above upper eyelid, normalized by face height
    nose    = _lm_to_px(landmark, NOSE_TIP_ID, frame_w, frame_h)
    chin    = _lm_to_px(landmark, CHIN_ID,     frame_w, frame_h)
    face_h  = np.linalg.norm(chin - nose) + 1e-6

    l_brow  = _lm_to_px(landmark, L_BROW_MID, frame_w, frame_h)
    r_brow  = _lm_to_px(landmark, R_BROW_MID, frame_w, frame_h)
    l_eye_t = _lm_to_px(landmark, L_EYE_TOP,  frame_w, frame_h)
    r_eye_t = _lm_to_px(landmark, R_EYE_TOP,  frame_w, frame_h)

    # brow ABOVE eyelid top → brow_y < eyelid_y → positive raise value
    l_raise    = float((l_eye_t[1] - l_brow[1]) / face_h)
    r_raise    = float((r_eye_t[1] - r_brow[1]) / face_h)
    brow_raise = float((l_raise + r_raise) / 2.0)

    return {
        "mouth_openness": mouth_openness,
        "smile_score"   : smile_score,
        "brow_raise"    : brow_raise
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class VideoPipeline:
    """
    End-to-end video analysis for interview communication assessment.

    Instantiate with paths, call run() to execute full pipeline.
    """

    def __init__(self, video_path: str, output_dir: str):
        self.video_path   = video_path
        self.output_dir   = ensure_dir(output_dir)
        self.results_path = os.path.join(output_dir, "video_results.json")
        self.chart_path   = os.path.join(output_dir, "video_dashboard.png")
        self.logger       = get_logger("VideoPipeline", log_dir=LOGS_DIR)

        # Video metadata (set in _open_video)
        self._fps          = 0.0
        self._total_frames = 0
        self._frame_w      = 0
        self._frame_h      = 0
        self._duration_s   = 0.0
        self._camera_matrix = None
        self._dist_coeffs   = None

        # Per-frame time series (populated in process_frames)
        self._timestamps     = []
        self._ear_values     = []
        self._yaw_values     = []
        self._pitch_values   = []
        self._roll_values    = []
        self._gaze_ratios    = []
        self._gaze_dirs      = []
        self._mouth_open     = []
        self._smile_scores   = []
        self._brow_raises    = []

        # Counters
        self._blink_counter       = 0
        self._face_absent_frames  = 0
        self._processed_frames    = 0

        # Computed scores (set in _compute_scores)
        self._scores = {}

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: Open video and build camera matrix
    # ─────────────────────────────────────────────────────────────────────────

    def _open_video(self) -> cv2.VideoCapture:
        """
        Open video file and extract metadata.

        Raises:
            FileNotFoundError : Video path does not exist.
            RuntimeError      : OpenCV cannot open the file.
        """
        assert_file_exists(self.video_path, "Video")

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {self.video_path}")

        self._fps          = cap.get(cv2.CAP_PROP_FPS)
        self._total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._duration_s   = self._total_frames / self._fps if self._fps > 0 else 0.0

        self.logger.info(
            f"Video opened — {os.path.basename(self.video_path)} | "
            f"{self._frame_w}×{self._frame_h} | "
            f"{self._fps:.1f} fps | "
            f"{self._total_frames} frames | "
            f"{self._duration_s:.1f}s"
        )
        self.logger.info(
            f"Processing ~{self._total_frames // FRAME_SKIP} frames "
            f"(every {FRAME_SKIP} frames)"
        )
        return cap

    def _build_camera_matrix(self) -> None:
        """
        Build approximate camera intrinsic matrix.

        Why focal_length = max(frame_w, frame_h):
            A standard approximation is focal_length ≈ frame_width.
            BUT: portrait videos (frame_h > frame_w) create severe pitch
            bias when using frame_w. Using max() handles both orientations.
            Within ~20–30% of a real webcam focal length — sufficient for
            relative rotation estimation.
        """
        focal_length = float(max(self._frame_w, self._frame_h))
        self._camera_matrix = np.array([
            [focal_length, 0.0,           self._frame_w / 2.0],
            [0.0,          focal_length,  self._frame_h / 2.0],
            [0.0,          0.0,           1.0                ]
        ], dtype=np.float64)
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: Main processing loop
    # ─────────────────────────────────────────────────────────────────────────

    def process_frames(self) -> None:
        """
        Process every FRAME_SKIP-th frame through all 4 analysis modules.

        cap is protected in try/finally — ensures release even on exception.

        EAR blink state machine:
            Count consecutive frames where EAR < threshold.
            When EAR rises back above threshold:
                if streak >= EAR_CONSEC_FRAMES → register 1 blink.
            This prevents noise spikes from registering as blinks.

        None values appended when face not detected:
            Keeps all time-series arrays aligned with self._timestamps.
            Downstream analysis uses clean() to filter Nones.
        """
        cap = self._open_video()
        self._build_camera_matrix()

        ear_below_streak = 0
        start_time       = time.time()
        frame_idx        = 0

        try:
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode        = False,    # Video mode: tracks across frames
                max_num_faces            = 1,         # Single speaker
                refine_landmarks         = True,      # CRITICAL: enables iris landmarks 468–477
                min_detection_confidence = 0.5,
                min_tracking_confidence  = 0.5
            ) as face_mesh:

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_idx += 1

                    # Frame skip: process every FRAME_SKIP-th frame only
                    if frame_idx % FRAME_SKIP != 0:
                        continue

                    self._processed_frames += 1
                    timestamp_s = round(frame_idx / self._fps, 3)
                    self._timestamps.append(timestamp_s)

                    # MediaPipe requires RGB; OpenCV reads BGR
                    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = face_mesh.process(rgb)

                    # ── No face detected ──────────────────────────────────────
                    if not results.multi_face_landmarks:
                        self._face_absent_frames += 1
                        ear_below_streak = 0
                        # Append None to keep all arrays index-aligned
                        for arr in [self._ear_values, self._yaw_values,
                                    self._pitch_values, self._roll_values,
                                    self._gaze_ratios, self._mouth_open,
                                    self._smile_scores, self._brow_raises]:
                            arr.append(None)
                        self._gaze_dirs.append(None)
                        continue

                    # ── Face detected ─────────────────────────────────────────
                    lm = results.multi_face_landmarks[0].landmark

                    # Module A: Head pose
                    yaw, pitch, roll = estimate_head_pose(
                        lm, self._frame_w, self._frame_h,
                        self._camera_matrix, self._dist_coeffs
                    )
                    self._yaw_values.append(yaw)
                    self._pitch_values.append(pitch)
                    self._roll_values.append(roll)

                    # Module B: EAR + blink state machine
                    l_ear   = compute_ear(lm, LEFT_EYE_IDS,  self._frame_w, self._frame_h)
                    r_ear   = compute_ear(lm, RIGHT_EYE_IDS, self._frame_w, self._frame_h)
                    avg_ear = (l_ear + r_ear) / 2.0
                    self._ear_values.append(avg_ear)

                    if avg_ear < EAR_THRESHOLD:
                        ear_below_streak += 1
                    else:
                        if ear_below_streak >= EAR_CONSEC_FRAMES:
                            self._blink_counter += 1
                        ear_below_streak = 0

                    # Module C: Gaze
                    gaze_ratio, gaze_dir = compute_gaze_ratio(
                        lm, self._frame_w, self._frame_h
                    )
                    self._gaze_ratios.append(gaze_ratio)
                    self._gaze_dirs.append(gaze_dir)

                    # Module D: Facial geometry
                    geo = compute_facial_geometry(lm, self._frame_w, self._frame_h)
                    self._mouth_open.append(geo["mouth_openness"])
                    self._smile_scores.append(geo["smile_score"])
                    self._brow_raises.append(geo["brow_raise"])

                    # Progress log every 50 processed frames
                    if self._processed_frames % 50 == 0:
                        elapsed     = time.time() - start_time
                        pct         = (frame_idx / self._total_frames) * 100
                        absent_pct  = (self._face_absent_frames / self._processed_frames) * 100
                        self.logger.debug(
                            f"[{pct:5.1f}%] frame {frame_idx}/{self._total_frames} | "
                            f"absent: {absent_pct:.0f}% | "
                            f"blinks: {self._blink_counter} | "
                            f"{elapsed:.0f}s elapsed"
                        )

        finally:
            cap.release()   # Always release — even on exception

        elapsed_total = time.time() - start_time
        face_present  = self._processed_frames - self._face_absent_frames
        self.logger.info(
            f"Processing complete in {elapsed_total:.1f}s | "
            f"frames: {self._processed_frames} | "
            f"face present: {face_present} | "
            f"blinks: {self._blink_counter}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: Compute all scores and metrics
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_scores(self) -> dict:
        """
        Derive all scores from raw per-frame time series.

        clean(lst): filters out None values appended during absent-face frames.

        Head pose normalization (critical design decision):
            Problem: absolute pitch is biased by camera placement angle.
                A phone held below face level shows pitch ≈ -15° to -25°
                even when the person is perfectly "forward-facing."
            Solution: score deviation from the video's OWN mean baseline.
                forward_facing = frames where abs(yaw - mean_yaw) ≤ YAW_THRESHOLD
                                 AND abs(pitch - mean_pitch) ≤ PITCH_THRESHOLD
            This treats the average position in this video as "neutral forward."
            Correct signal = "how much does the head deviate from its own position?"
        """
        def clean(lst):
            return [x for x in lst if x is not None]

        # ── 1. Presence ───────────────────────────────────────────────────────
        face_present_frames = self._processed_frames - self._face_absent_frames
        presence_pct        = (
            round(face_present_frames / self._processed_frames * 100, 1)
            if self._processed_frames > 0 else 0.0
        )

        # ── 2. Blink rate ─────────────────────────────────────────────────────
        video_min      = self._duration_s / 60.0
        blinks_per_min = round(self._blink_counter / video_min, 1) if video_min > 0 else 0.0

        if blinks_per_min < 6:
            blink_status = "very_low — possible stiff gaze or detection miss"
        elif blinks_per_min < BLINK_NORMAL_LOW:
            blink_status = "below_normal — concentrated but possibly tense"
        elif blinks_per_min <= BLINK_NORMAL_HIGH:
            blink_status = "normal — relaxed and attentive"
        elif blinks_per_min <= 28:
            blink_status = "elevated — mild stress or dry environment"
        else:
            blink_status = "high — possible anxiety or detection noise"

        # ── 3. Head pose ──────────────────────────────────────────────────────
        yaw_c   = clean(self._yaw_values)
        pitch_c = clean(self._pitch_values)
        roll_c  = clean(self._roll_values)

        if yaw_c:
            mean_yaw   = float(np.mean(yaw_c))
            std_yaw    = float(np.std(yaw_c))
            mean_pitch = float(np.mean(pitch_c))
            std_pitch  = float(np.std(pitch_c))
            mean_roll  = float(np.mean(roll_c))
            std_roll   = float(np.std(roll_c))

            # Normalized forward-facing: deviates from video's own baseline
            fwd_count = sum(
                1 for y, p in zip(yaw_c, pitch_c)
                if abs(y - mean_yaw)   <= YAW_THRESHOLD
                and abs(p - mean_pitch) <= PITCH_THRESHOLD
            )
            head_fwd_pct = round(fwd_count / len(yaw_c) * 100, 1)

            head_movement_score = round(
                float(np.clip(
                    100.0 - ((std_yaw + std_pitch) / HEAD_MOVEMENT_MAX_STD) * 100,
                    0.0, 100.0
                )), 1
            )
        else:
            mean_yaw = std_yaw = mean_pitch = std_pitch = mean_roll = std_roll = 0.0
            head_fwd_pct = head_movement_score = 0.0

        head_pose_score = round(
            HEAD_POSE_FWD_WEIGHT * head_fwd_pct +
            HEAD_POSE_MOVEMENT_WEIGHT * head_movement_score, 1
        )

        # ── 4. Head nod detection ─────────────────────────────────────────────
        if len(pitch_c) > 10:
            pitch_arr    = np.array(pitch_c)
            kernel       = np.ones(NOD_SMOOTH_WINDOW) / NOD_SMOOTH_WINDOW
            pitch_smooth = np.convolve(pitch_arr, kernel, mode='valid') \
                           if len(pitch_arr) >= NOD_SMOOTH_WINDOW else pitch_arr

            # find_peaks on inverted signal finds valleys (downward dips = nod)
            nod_peaks, _ = find_peaks(
                -pitch_smooth,
                distance   = NOD_MIN_DISTANCE,
                prominence = NOD_MIN_PROMINENCE
            )
            nod_count       = len(nod_peaks)
            nods_per_minute = round(nod_count / video_min, 1) if video_min > 0 else 0.0

            if nods_per_minute < 2:
                nod_interp = "minimal — low nonverbal engagement signals"
            elif nods_per_minute < 6:
                nod_interp = "moderate — some engagement nods present"
            elif nods_per_minute < 12:
                nod_interp = "active — good nonverbal engagement"
            else:
                nod_interp = "very frequent — possibly nervous or emphatic"
        else:
            nod_count = 0
            nods_per_minute = 0.0
            nod_interp = "insufficient data"

        # ── 5. Gaze analysis ──────────────────────────────────────────────────
        gaze_c = clean(self._gaze_ratios)
        if gaze_c:
            total_g         = len(gaze_c)
            gaze_center_pct = round(sum(GAZE_CENTER_LOW <= g <= GAZE_CENTER_HIGH
                                        for g in gaze_c) / total_g * 100, 1)
            gaze_left_pct   = round(sum(g < GAZE_CENTER_LOW  for g in gaze_c) / total_g * 100, 1)
            gaze_right_pct  = round(sum(g > GAZE_CENTER_HIGH for g in gaze_c) / total_g * 100, 1)
            mean_gaze_ratio = round(float(np.mean(gaze_c)), 4)
        else:
            gaze_center_pct = gaze_left_pct = gaze_right_pct = 0.0
            mean_gaze_ratio = 0.5

        # ── 6. Facial geometry ────────────────────────────────────────────────
        mouth_c = clean(self._mouth_open)
        smile_c = clean(self._smile_scores)
        brow_c  = clean(self._brow_raises)

        if mouth_c:
            mean_mouth = round(float(np.mean(mouth_c)), 4)
            mean_smile = round(float(np.mean(smile_c)), 4)
            mean_brow  = round(float(np.mean(brow_c)),  4)
            smile_pct  = round(
                sum(s > SMILE_THRESHOLD for s in smile_c) / len(smile_c) * 100, 1
            )
            # Stability = std of smile + brow (mouth excluded — moves with speech)
            expr_std       = float(np.std(smile_c)) + float(np.std(brow_c))
            expr_stability = round(
                float(np.clip(100.0 - (expr_std / EXPR_STABILITY_MAX_STD) * 100, 0.0, 100.0)), 1
            )
        else:
            mean_mouth = mean_smile = mean_brow = smile_pct = expr_stability = 0.0

        self._scores = {
            "presence_score"      : presence_pct,
            "face_present_frames" : face_present_frames,
            "blink_counter"       : self._blink_counter,
            "blinks_per_minute"   : blinks_per_min,
            "blink_status"        : blink_status,
            "mean_yaw"            : round(mean_yaw,   2),
            "std_yaw"             : round(std_yaw,    2),
            "mean_pitch"          : round(mean_pitch, 2),
            "std_pitch"           : round(std_pitch,  2),
            "mean_roll"           : round(mean_roll,  2),
            "head_fwd_pct"        : head_fwd_pct,
            "head_movement_score" : head_movement_score,
            "head_pose_score"     : head_pose_score,
            "nod_count"           : nod_count,
            "nods_per_minute"     : nods_per_minute,
            "nod_interpretation"  : nod_interp,
            "gaze_center_pct"     : gaze_center_pct,
            "gaze_left_pct"       : gaze_left_pct,
            "gaze_right_pct"      : gaze_right_pct,
            "mean_gaze_ratio"     : mean_gaze_ratio,
            "mean_mouth"          : mean_mouth,
            "mean_smile"          : mean_smile,
            "mean_brow"           : mean_brow,
            "smile_pct"           : smile_pct,
            "expr_stability"      : expr_stability,
        }

        self.logger.info(
            f"Scores — presence: {presence_pct}% | "
            f"head pose: {head_pose_score}/100 | "
            f"gaze center: {gaze_center_pct}% | "
            f"blinks/min: {blinks_per_min} | "
            f"expr stability: {expr_stability}/100"
        )
        return self._scores

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: Dashboard
    # ─────────────────────────────────────────────────────────────────────────

    def generate_dashboard(self) -> str:
        """
        6-panel dark-theme dashboard showing all video metrics over time.
        plt.close(fig) always called — prevents memory accumulation.
        """
        s = self._scores

        DARK   = '#1a1a2e'; GRID  = '#2a2a3e'; TEXT   = '#e0e0e0'
        BLUE   = '#4fc3f7'; GREEN = '#66bb6a'; ORANGE = '#ffa726'
        RED    = '#ef5350'; PURPLE= '#ab47bc'; TEAL   = '#26c6da'

        def style_ax(ax, title, xlabel='', ylabel='', ylim=None):
            ax.set_facecolor(DARK)
            ax.set_title(title, color=TEXT, fontsize=10, fontweight='bold', pad=8)
            ax.set_xlabel(xlabel, color=TEXT, fontsize=8)
            ax.set_ylabel(ylabel, color=TEXT, fontsize=8)
            ax.tick_params(colors=TEXT, labelsize=7)
            for sp in ax.spines.values():
                sp.set_color(GRID)
            ax.grid(True, color=GRID, linewidth=0.5, alpha=0.7)
            if ylim:
                ax.set_ylim(ylim)

        fig = plt.figure(figsize=(20, 13), facecolor='#0d0d1a')
        fig.suptitle(
            'Phase 3  —  Video Analysis Dashboard\nAI Interview Analyzer',
            fontsize=17, fontweight='bold', color='white', y=0.99
        )
        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.35)

        # Build plot-ready arrays (None → NaN for matplotlib line continuity)
        valid_t   = [self._timestamps[i] for i, v in enumerate(self._ear_values) if v is not None]
        ear_valid = [v for v in self._ear_values if v is not None]
        yaw_plot  = [v if v is not None else np.nan for v in self._yaw_values]
        gaze_plot = [v if v is not None else np.nan for v in self._gaze_ratios]
        smil_plot = [v if v is not None else np.nan for v in self._smile_scores]
        mout_plot = [v if v is not None else np.nan for v in self._mouth_open]

        # Plot 1: EAR with blink zones
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(valid_t, ear_valid, color=BLUE, linewidth=0.9, label='EAR')
        ax1.axhline(EAR_THRESHOLD, color=RED, linewidth=1.3, linestyle='--',
                    label=f'Blink threshold ({EAR_THRESHOLD})')
        ax1.fill_between(valid_t, ear_valid, EAR_THRESHOLD,
                         where=[e < EAR_THRESHOLD for e in ear_valid],
                         color=RED, alpha=0.35, label='Blink regions')
        style_ax(ax1, 'Eye Aspect Ratio (EAR) — Blink Detection',
                 'Time (s)', 'EAR value', ylim=(0, 0.5))
        ax1.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT, loc='upper right')

        # Plot 2: Blink rate
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.set_facecolor(DARK)
        ax2.set_title('Blink Rate', color=TEXT, fontsize=10, fontweight='bold')
        bpm_color = GREEN if BLINK_NORMAL_LOW <= s["blinks_per_minute"] <= BLINK_NORMAL_HIGH else ORANGE
        ax2.barh(['Detected'], [s["blinks_per_minute"]], color=bpm_color, height=0.4)
        ax2.axvline(BLINK_NORMAL_LOW,  color=GREEN, linestyle='--', linewidth=1.2, alpha=0.7)
        ax2.axvline(BLINK_NORMAL_HIGH, color=GREEN, linestyle='--', linewidth=1.2, alpha=0.7)
        ax2.set_xlim(0, max(30, s["blinks_per_minute"] + 5))
        ax2.set_xlabel('Blinks/minute', color=TEXT, fontsize=8)
        ax2.tick_params(colors=TEXT, labelsize=8)
        for sp in ax2.spines.values():
            sp.set_color(GRID)
        ax2.grid(True, color=GRID, linewidth=0.5, alpha=0.7, axis='x')
        ax2.text(s["blinks_per_minute"] + 0.5, 0, f'{s["blinks_per_minute"]}/min',
                 va='center', color=TEXT, fontsize=10, fontweight='bold')

        # Plot 3: Head yaw over time
        ax3 = fig.add_subplot(gs[1, :2])
        ax3.plot(self._timestamps, yaw_plot, color=ORANGE, linewidth=0.9, label='Yaw (°)')
        ax3.axhline(0, color='white', linewidth=0.6, alpha=0.4)
        ax3.axhline( YAW_THRESHOLD, color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
        ax3.axhline(-YAW_THRESHOLD, color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
        ax3.fill_between(self._timestamps, -YAW_THRESHOLD, YAW_THRESHOLD,
                         color=GREEN, alpha=0.07, label=f'Forward zone (±{YAW_THRESHOLD}°)')
        style_ax(ax3, 'Head Yaw Over Time  (Left ← 0 → Right)', 'Time (s)', 'Yaw (degrees)')
        ax3.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

        # Plot 4: Score bar chart
        ax4 = fig.add_subplot(gs[1, 2])
        cats   = ['Presence', 'Head\nPose', 'Center\nGaze', 'Expression\nStability']
        scores = [s["presence_score"], s["head_pose_score"],
                  s["gaze_center_pct"], s["expr_stability"]]
        bcols  = [GREEN if sc >= 70 else ORANGE if sc >= 50 else RED for sc in scores]
        bars   = ax4.bar(cats, scores, color=bcols, width=0.5, edgecolor='none')
        ax4.axhline(70, color='white', linewidth=0.9, linestyle='--', alpha=0.5)
        ax4.set_ylim(0, 115)
        for bar, sc in zip(bars, scores):
            ax4.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 2, f'{sc:.0f}',
                     ha='center', va='bottom', color=TEXT, fontsize=9, fontweight='bold')
        style_ax(ax4, 'Video Metric Scores', '', 'Score / %')

        # Plot 5: Gaze ratio over time
        ax5 = fig.add_subplot(gs[2, :2])
        ax5.plot(self._timestamps, gaze_plot, color=PURPLE, linewidth=0.9, label='Iris ratio')
        ax5.axhline(0.5, color='white', linewidth=0.6, alpha=0.5)
        ax5.axhline(GAZE_CENTER_LOW,  color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
        ax5.axhline(GAZE_CENTER_HIGH, color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
        ax5.fill_between(self._timestamps, GAZE_CENTER_LOW, GAZE_CENTER_HIGH,
                         color=GREEN, alpha=0.08, label='Eye-contact zone')
        style_ax(ax5,
                 'Gaze Direction Proxy  ⚠️  Iris position only — NOT verified eye tracking',
                 'Time (s)', 'Iris ratio (0.5 = center)', ylim=(0, 1))
        ax5.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

        # Plot 6: Mouth + smile
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.plot(self._timestamps, mout_plot, color=TEAL,  linewidth=0.8, label='Mouth open')
        ax6.plot(self._timestamps, smil_plot, color=GREEN, linewidth=0.8,
                 label='Smile proxy', alpha=0.85)
        ax6.axhline(0, color='white', linewidth=0.4, alpha=0.3)
        style_ax(ax6, 'Facial Geometry — Mouth & Smile', 'Time (s)', 'Geometric value')
        ax6.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

        plt.savefig(self.chart_path, dpi=150, bbox_inches='tight', facecolor='#0d0d1a')
        plt.close(fig)   # Always close — prevents memory accumulation
        self.logger.info(f"Dashboard saved → {self.chart_path}")
        return self.chart_path

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5: Save Results
    # ─────────────────────────────────────────────────────────────────────────

    def save_results(self) -> dict:
        """
        Save video_results.json — structured output for Phase 4 scoring engine.
        Uses utf-8 encoding explicitly — prevents UnicodeEncodeError on some
        Windows locale configurations.
        """
        s = self._scores
        video_results = {
            "phase"      : "3 — Video Pipeline",
            "video_file" : os.path.basename(self.video_path),

            "video_metadata": {
                "fps"             : round(self._fps, 2),
                "total_frames"    : self._total_frames,
                "duration_seconds": round(self._duration_s, 2),
                "resolution"      : f"{self._frame_w}x{self._frame_h}",
                "frames_processed": self._processed_frames,
                "frame_skip"      : FRAME_SKIP
            },

            "face_presence": {
                "face_present_frames" : s["face_present_frames"],
                "face_absent_frames"  : self._face_absent_frames,
                "presence_percentage" : s["presence_score"],
                "presence_score_100"  : s["presence_score"]
            },

            "blink_detection": {
                "total_blinks"     : s["blink_counter"],
                "blinks_per_minute": s["blinks_per_minute"],
                "ear_threshold"    : EAR_THRESHOLD,
                "consec_frames_req": EAR_CONSEC_FRAMES,
                "status"           : s["blink_status"],
                "normal_range"     : f"{BLINK_NORMAL_LOW}–{BLINK_NORMAL_HIGH} blinks/min"
            },

            "head_pose": {
                "mean_yaw_deg"       : s["mean_yaw"],
                "mean_pitch_deg"     : s["mean_pitch"],
                "mean_roll_deg"      : s["mean_roll"],
                "std_yaw_deg"        : s["std_yaw"],
                "std_pitch_deg"      : s["std_pitch"],
                "forward_facing_pct" : s["head_fwd_pct"],
                "head_movement_score": s["head_movement_score"],
                "head_pose_score_100": s["head_pose_score"],
                "thresholds"         : {
                    "yaw_limit_deg"  : YAW_THRESHOLD,
                    "pitch_limit_deg": PITCH_THRESHOLD
                }
            },

            "gaze_estimation": {
                "method"          : "iris_position_ratio",
                "HONEST_WARNING"  : (
                    "This is NOT true gaze tracking. Measures iris center "
                    "position relative to eye corners. Suitable as proxy only."
                ),
                "center_gaze_pct" : s["gaze_center_pct"],
                "left_gaze_pct"   : s["gaze_left_pct"],
                "right_gaze_pct"  : s["gaze_right_pct"],
                "mean_iris_ratio" : s["mean_gaze_ratio"],
                "center_zone"     : f"{GAZE_CENTER_LOW}–{GAZE_CENTER_HIGH}"
            },

            "facial_geometry": {
                "method"               : "mediapipe_landmark_distances",
                "mean_mouth_openness"  : s["mean_mouth"],
                "smile_presence_pct"   : s["smile_pct"],
                "mean_smile_score"     : s["mean_smile"],
                "mean_brow_raise"      : s["mean_brow"],
                "expression_stability" : s["expr_stability"],
                "smile_threshold_used" : SMILE_THRESHOLD,
                "stability_note"       : (
                    "mouth_openness excluded from stability — "
                    "mouth movement reflects speech, not nervousness"
                )
            },

            "head_nod": {
                "method"         : "pitch_valley_detection",
                "HONEST_WARNING" : (
                    "Cannot distinguish listening-nods from speech-emphasis "
                    "nods. Proxy signal only."
                ),
                "total_nods"     : s["nod_count"],
                "nods_per_minute": s["nods_per_minute"],
                "interpretation" : s["nod_interpretation"]
            },

            "honest_limitations": [
                "Head pose uses generic 3D face model — angles are relative estimates, not absolute",
                "Gaze ratio measures iris displacement within eye corners — NOT verified eye-tracking",
                "Blink count may include noise from rapid head movements or lighting flicker",
                "Expression scores are geometric proxies — no emotion classification attempted",
                "All metrics degrade in low lighting, extreme angles (>45°), or face occlusion",
                "Face absence may be looking sideways, not leaving frame"
            ]
        }

        save_json(video_results, self.results_path)
        self.logger.info(f"Results saved → {self.results_path}")
        return video_results

    # ─────────────────────────────────────────────────────────────────────────
    # ORCHESTRATOR
    # ─────────────────────────────────────────────────────────────────────────

    def run(self) -> dict:
        self.logger.info("=" * 60)
        self.logger.info("VIDEO PIPELINE — START")
        self.logger.info(f"Video  : {self.video_path}")
        self.logger.info(f"Output : {self.output_dir}")
        self.logger.info("=" * 60)

        self.process_frames()
        self._compute_scores()
        self.generate_dashboard()
        results = self.save_results()

        s = self._scores
        self.logger.info("=" * 60)
        self.logger.info("VIDEO PIPELINE — COMPLETE")
        self.logger.info(f"  Presence score     : {s['presence_score']}%")
        self.logger.info(f"  Head pose score    : {s['head_pose_score']}/100  ({s['head_fwd_pct']}% forward)")
        self.logger.info(f"  Center gaze        : {s['gaze_center_pct']}%  (proxy)")
        self.logger.info(f"  Blink rate         : {s['blinks_per_minute']}/min  [{s['blink_status']}]")
        self.logger.info(f"  Smile presence     : {s['smile_pct']}%")
        self.logger.info(f"  Expression stability: {s['expr_stability']}/100")
        self.logger.info(f"  Nods/min           : {s['nods_per_minute']}  [{s['nod_interpretation']}]")
        self.logger.info(f"  Results JSON       : {self.results_path}")
        self.logger.info(f"  Dashboard PNG      : {self.chart_path}")
        self.logger.info("=" * 60)

        return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Video Pipeline — Phase 3")
    parser.add_argument("--video",  required=True, help="Path to input video file")
    parser.add_argument("--output", default=VIDEO_OUTPUT_DIR)
    args = parser.parse_args()

    VideoPipeline(video_path=args.video, output_dir=args.output).run()