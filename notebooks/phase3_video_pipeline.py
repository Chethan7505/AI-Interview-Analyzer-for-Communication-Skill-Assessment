# %%


# %%
# ================================================================
# PHASE 3 — VIDEO PIPELINE
# AI Interview Analyzer | Chethan Chirag M | BCA 6th Sem
# ================================================================
#
# WHAT THIS BUILDS:
#   Module 1 → Face presence tracking
#   Module 2 → Head pose estimation (yaw / pitch / roll)
#   Module 3 → Gaze direction proxy (iris position)
#   Module 4 → Blink detection (Eye Aspect Ratio)
#   Module 5 → Facial geometry (smile, mouth, brow — expression stability)
#   Module 6 → Dashboard visualization
#   Module 7 → Save video_results.json
#
# TOOLS USED:
#   MediaPipe FaceMesh → 478 landmarks (468 face + 10 iris)
#   OpenCV             → video frame reading + solvePnP head pose
#   scipy.signal       → peak detection for blink counting
#   NumPy              → geometry calculations
#   Matplotlib         → dashboard charts
# ================================================================

import cv2
import mediapipe as mp
import numpy as np
import json
import os
import time
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import find_peaks
from collections import defaultdict

# Version check
print(f"OpenCV     : {cv2.__version__}")
print(f"MediaPipe  : {mp.__version__}")
print(f"NumPy      : {np.__version__}")

# ── PATHS ────────────────────────────────────────────────────────
VIDEO_PATH         = r"C:\Users\Chinm\input\sample_interview5.mp4"
OUTPUT_DIR         = r"C:\Users\Chinm\output"
VIDEO_RESULTS_PATH = os.path.join(OUTPUT_DIR, "video_results.json")
VIDEO_DASHBOARD    = os.path.join(OUTPUT_DIR, "video_dashboard.png")

os.makedirs(OUTPUT_DIR, exist_ok=True)
assert os.path.exists(VIDEO_PATH), f"Video not found: {VIDEO_PATH}"

# ── PROCESSING CONFIGURATION ─────────────────────────────────────
FRAME_SKIP         = 2      # Process every 2nd frame → halves compute time
                             # For 30fps video: you get 15 measurements/second
                             # Fine-grained enough for all our metrics

EAR_THRESHOLD      = 0.22   # Eye Aspect Ratio below this = blink
                             # Open eye: ~0.25–0.35 | Blink: drops to ~0.10–0.20
                             # 0.22 is empirically safe for most faces

EAR_CONSEC_FRAMES  = 2      # Minimum consecutive frames of EAR < threshold
                             # to register ONE blink. Prevents noise spikes.

YAW_THRESHOLD      = 15.0   # Degrees. Beyond ±15° = turning head left/right
                             # "Not looking at interviewer" zone

PITCH_THRESHOLD    = 15.0   # Degrees. Beyond ±15° = looking up/down
                             # Tilting head up/down excessively

GAZE_CENTER_LOW    = 0.35   # Iris ratio < 0.35 = looking left (off camera)
GAZE_CENTER_HIGH   = 0.65   # Iris ratio > 0.65 = looking right (off camera)
                             # Between 0.35–0.65 = roughly centered = "eye contact"

print("\n✅ Configuration loaded")
print(f"   Frame skip         : every {FRAME_SKIP} frames")
print(f"   EAR blink threshold: {EAR_THRESHOLD}")
print(f"   Head yaw/pitch zone: ±{YAW_THRESHOLD}° / ±{PITCH_THRESHOLD}°")
print(f"   Gaze center zone   : {GAZE_CENTER_LOW}–{GAZE_CENTER_HIGH}")

# %%
# ================================================================
# MEDIAPIPE FACEMESH — LANDMARK INDEX REFERENCE
# ================================================================
#
# MediaPipe FaceMesh produces 468 face landmarks in normalized
# 3D coordinates (x, y, z) where:
#   x: 0.0 = left edge, 1.0 = right edge of image
#   y: 0.0 = top edge,  1.0 = bottom edge of image
#   z: depth relative to nose (negative = farther back)
#
# With refine_landmarks=True, you get 10 additional iris landmarks:
#   Landmarks 468–472: RIGHT iris (468 = iris center)
#   Landmarks 473–477: LEFT iris  (473 = iris center)
#
# These iris landmarks are what make gaze estimation possible
# without any extra model — pure geometry.
# ================================================================

# ── HEAD POSE — 6 stable anatomical points for solvePnP ─────────
# These 6 points must map to MODEL_POINTS_3D in exact same order
HEAD_POSE_IDS = [4, 152, 263, 33, 287, 57]
#                │   │    │    │   │    └── Right mouth corner
#                │   │    │    │   └─────── Left mouth corner
#                │   │    │    └─────────── Right eye outer corner
#                │   │    └──────────────── Left eye outer corner
#                │   └───────────────────── Chin
#                └───────────────────────── Nose tip

# ── EAR BLINK DETECTION — 6 points per eye ──────────────────────
# Order required by EAR formula: outer, upper-outer, upper-inner,
#                                 inner, lower-inner, lower-outer
LEFT_EYE_IDS  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDS = [33,  160, 158, 133, 153, 144]

# ── IRIS (needs refine_landmarks=True) ──────────────────────────
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER  = 473

# Eye corner landmarks for gaze ratio computation
R_EYE_OUTER = 33    # Right eye outer corner (farther from nose)
R_EYE_INNER = 133   # Right eye inner corner (closer to nose)
L_EYE_INNER = 362   # Left eye inner corner  (closer to nose)
L_EYE_OUTER = 263   # Left eye outer corner  (farther from nose)

# ── FACIAL GEOMETRY ─────────────────────────────────────────────
MOUTH_LEFT   = 61   # Left corner of mouth
MOUTH_RIGHT  = 291  # Right corner of mouth
UPPER_LIP_C  = 13   # Center of upper lip
LOWER_LIP_C  = 14   # Center of lower lip

# Eyebrow midpoints
L_BROW_MID   = 282  # Left eyebrow midpoint
R_BROW_MID   = 52   # Right eyebrow midpoint

# Upper eyelid top points (reference for eyebrow raise)
L_EYE_TOP    = 386  # Topmost point of left upper eyelid
R_EYE_TOP    = 159  # Topmost point of right upper eyelid

# Face height reference
NOSE_TIP_ID  = 4
CHIN_ID      = 152

print("✅ Landmark indices defined")
print(f"   Head pose landmarks : {HEAD_POSE_IDS}")
print(f"   Left eye (EAR)      : {LEFT_EYE_IDS}")
print(f"   Right eye (EAR)     : {RIGHT_EYE_IDS}")
print(f"   Iris (gaze)         : L={LEFT_IRIS_CENTER}, R={RIGHT_IRIS_CENTER}")

# %%
# ================================================================
# 3D FACE MODEL — REQUIRED FOR HEAD POSE (solvePnP)
# ================================================================
#
# HOW HEAD POSE ESTIMATION WORKS — THE REAL EXPLANATION:
#
# We have: 6 face landmarks as 2D pixel coordinates (detected live)
# We need: "how is this head rotated in 3D space?"
#
# OpenCV's solvePnP solves this by finding the rotation (and
# translation) that best aligns a KNOWN 3D face model to the
# OBSERVED 2D image points.
#
# Think of it like this:
#   - The 3D model is a fixed "template face" with known dimensions
#   - Your detected 2D landmarks are the "projection" of that face
#   - solvePnP reverse-engineers: "what 3D rotation would produce
#     these exact 2D projections?"
#
# IMPORTANT: These 3D coordinates are a GENERIC face model (in mm).
# They are NOT your exact face. The rotation estimate is still
# accurate because the RELATIVE positions of landmarks are what
# matters, not absolute size.
#
# The 6 points MUST match HEAD_POSE_IDS in exact order:
# [nose, chin, left_eye_outer, right_eye_outer, left_mouth, right_mouth]
# ================================================================

MODEL_POINTS_3D = np.array([
    ( 0.0,    0.0,    0.0  ),  # Nose tip        (landmark 4)
    ( 0.0,  -63.6,  -12.5 ),  # Chin            (landmark 152)
    (-43.3,  32.7,  -26.0 ),  # Left eye outer  (landmark 263)
    ( 43.3,  32.7,  -26.0 ),  # Right eye outer (landmark 33)
    (-28.9, -28.9,  -24.1 ),  # Left mouth      (landmark 287)
    ( 28.9, -28.9,  -24.1 ),  # Right mouth     (landmark 57)
], dtype=np.float64)

# Explanation of axes:
#   X: positive = right of face (from subject's perspective)
#   Y: positive = downward
#   Z: positive = toward camera (nose sticks out = positive)

print("✅ 3D face model loaded")
print(f"   Shape: {MODEL_POINTS_3D.shape}  (6 points × 3 coordinates)")
print(f"   Units: millimeters (approximate generic human face)")

# %%
# ================================================================
# MODULE A — HEAD POSE ESTIMATION
# ================================================================
#
# RETURNS: yaw, pitch, roll in degrees
#
# yaw   = left/right head rotation (+ = turned right, - = turned left)
# pitch = up/down head tilt (+ = looking down, - = looking up)
# roll  = sideways head lean (+ = leaning right, - = leaning left)
#
# PROCESS:
#  1. Extract 6 landmark pixel coordinates from MediaPipe
#  2. Build approximate camera matrix from frame dimensions
#     (no physical camera calibration — approximation only)
#  3. cv2.solvePnP → rotation vector (Rodrigues format)
#  4. cv2.Rodrigues → rotation matrix (3×3)
#  5. cv2.RQDecomp3x3 → Euler angles (degrees)
# ================================================================

def estimate_head_pose(landmarks, frame_w, frame_h, camera_matrix, dist_coeffs):
    """
    Estimate head rotation (yaw, pitch, roll) in degrees.
    Returns (None, None, None) if solvePnP fails.
    """
    # Extract 2D pixel coordinates for the 6 head pose landmarks
    image_pts_2d = []
    for idx in HEAD_POSE_IDS:
        lm = landmarks[idx]
        # MediaPipe gives normalized coords — multiply by image dimensions
        image_pts_2d.append([lm.x * frame_w, lm.y * frame_h])
    image_pts_2d = np.array(image_pts_2d, dtype=np.float64)

    # solvePnP: finds rotation_vec and translation_vec
    # SOLVEPNP_ITERATIVE = Levenberg-Marquardt optimization (most stable)
    success, rotation_vec, translation_vec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_pts_2d,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None, None, None

    # Rodrigues: rotation vector (3×1) → rotation matrix (3×3)
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)

    # RQDecomp3x3: rotation matrix → Euler angles (degrees)
    # Returns: angles[0]=pitch, angles[1]=yaw, angles[2]=roll
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)

    pitch = float(angles[0])
    yaw   = float(angles[1])
    roll  = float(angles[2])

    return yaw, pitch, roll


print("✅ Module A — Head Pose: defined")

# %%
# ================================================================
# MODULE B — EYE ASPECT RATIO (EAR) — BLINK DETECTION
# ================================================================
#
# ORIGINAL PAPER: Soukupova & Cech (2016) — "Real-Time Eye Blink
# Detection using Facial Landmarks"
#
# THE EAR FORMULA:
#
#        ||P2-P6|| + ||P3-P5||
# EAR = ─────────────────────────
#              2 * ||P1-P4||
#
# Where:
#   P1 = outer corner of eye (horizontal reference)
#   P4 = inner corner of eye (other horizontal reference)
#   P2, P3 = two upper eyelid points
#   P5, P6 = two lower eyelid points
#
# WHY THIS WORKS:
#   When eye is OPEN:  numerator is large (lid gap), EAR ≈ 0.25–0.35
#   When eye is CLOSED: numerator collapses to near 0,  EAR ≈ 0.05–0.15
#   A blink is: EAR drops below threshold for ~2-3 frames, then recovers
#
# We average left and right eye EAR to reduce noise.
# ================================================================

def compute_ear(landmarks, eye_ids, frame_w, frame_h):
    """
    Compute Eye Aspect Ratio for one eye.
    eye_ids order: [outer, upper-outer, upper-inner, inner, lower-inner, lower-outer]
    """
    # Convert all 6 landmark indices to pixel coordinates
    def to_px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * frame_w, lm.y * frame_h])

    p1, p2, p3, p4, p5, p6 = [to_px(i) for i in eye_ids]

    # Vertical eye openness: two measurements for robustness
    vertical_1 = np.linalg.norm(p2 - p6)   # upper-outer to lower-outer
    vertical_2 = np.linalg.norm(p3 - p5)   # upper-inner to lower-inner

    # Horizontal eye width (reference denominator)
    horizontal = np.linalg.norm(p1 - p4)

    # EAR formula — 1e-6 prevents division by zero
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)
    return float(ear)


print("✅ Module B — EAR Blink Detection: defined")
print(f"   Blink threshold: EAR < {EAR_THRESHOLD}")
print(f"   Consec. frames : {EAR_CONSEC_FRAMES}")

# %%
# ================================================================
# MODULE C — GAZE DIRECTION PROXY (Iris Position)
# ================================================================
#
# WHAT THIS ACTUALLY DOES (be honest):
#   Measures where the iris center sits WITHIN the eye socket.
#   If the iris is centered between the two eye corners → looking forward.
#   If the iris shifts toward the nose → looking in that direction.
#
# WHAT THIS DOES NOT DO:
#   It is NOT 3D gaze tracking.
#   It does NOT tell you where on screen the person is looking.
#   True gaze tracking requires corneal reflection (Purkinje image)
#   analysis or a calibrated IR eye tracker (Tobii, etc.).
#
# WHY WE USE IT ANYWAY:
#   In an interview setting, "looking at camera" = "maintaining
#   eye contact." If iris is roughly centered = candidate is
#   probably looking at the camera. If iris shifts consistently
#   to one side = candidate is looking at notes, screen edge, etc.
#   This is a USEFUL PROXY for interview assessment even if it's
#   not scientifically precise.
#
# GAZE RATIO INTERPRETATION:
#   Right eye: outer corner (farther from nose) is landmark 33
#              inner corner (nose side)         is landmark 133
#   Left eye:  inner corner (nose side)         is landmark 362
#              outer corner (farther from nose) is landmark 263
#
#   ratio = 0.0 → iris at outer edge (looking toward nose = inward)
#   ratio = 0.5 → iris centered = looking straight (at camera)
#   ratio = 1.0 → iris at inner edge (looking outward away from nose)
# ================================================================

def compute_gaze_ratio(landmarks, frame_w, frame_h):
    """
    Returns:
      avg_ratio : float (0.0–1.0), 0.5 = centered
      direction : "center" | "left" | "right"
    """
    def to_px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * frame_w, lm.y * frame_h])

    # ── Right eye ─────────────────────────────────────────────────
    r_iris  = to_px(RIGHT_IRIS_CENTER)
    r_outer = to_px(R_EYE_OUTER)      # smaller x (left side of image)
    r_inner = to_px(R_EYE_INNER)      # larger x (right side of image)

    # Ratio: where is iris between outer and inner corner
    r_eye_width = r_inner[0] - r_outer[0] + 1e-6
    r_ratio = (r_iris[0] - r_outer[0]) / r_eye_width

    # ── Left eye ──────────────────────────────────────────────────
    l_iris  = to_px(LEFT_IRIS_CENTER)
    l_inner = to_px(L_EYE_INNER)      # smaller x
    l_outer = to_px(L_EYE_OUTER)      # larger x

    l_eye_width = l_outer[0] - l_inner[0] + 1e-6
    l_ratio = (l_iris[0] - l_inner[0]) / l_eye_width

    # Average both eyes
    avg_ratio = float((r_ratio + l_ratio) / 2.0)
    avg_ratio = max(0.0, min(1.0, avg_ratio))   # clamp to [0, 1]

    # Classify direction
    if avg_ratio < GAZE_CENTER_LOW:
        direction = "left"
    elif avg_ratio > GAZE_CENTER_HIGH:
        direction = "right"
    else:
        direction = "center"

    return avg_ratio, direction


print("✅ Module C — Gaze Direction Proxy: defined")
print("⚠️  HONEST NOTE: This is iris position proxy — NOT true eye tracking")

# %%
# ================================================================
# MODULE D — FACIAL GEOMETRY (Expression Stability Proxy)
# ================================================================
#
# WHY GEOMETRY INSTEAD OF FER (deep learning classifier):
#   See Phase 3 notes above. TL;DR:
#   - FER accuracy too low (~60–65%) in interview conditions
#   - Our landmark distances are MEASURABLE and EXPLAINABLE
#   - We don't need "angry/happy/sad" — we need stability metrics
#
# WHAT WE MEASURE:
#
#   1. Mouth openness (MAR — Mouth Aspect Ratio)
#      = mouth_height / mouth_width
#      Open mouth = talking, yawning, surprise
#      Measures: how much the candidate is speaking clearly
#
#   2. Smile proxy (Mouth corner height)
#      = Are the mouth corners higher (smaller y) than lip center?
#      Positive score = corners are raised = smile-like expression
#      Measures: warmth, positivity in communication
#
#   3. Eyebrow raise
#      = Distance between eyebrow and upper eyelid, normalized
#      Higher value = raised eyebrows = engagement / emphasis
#      Measures: expressiveness, active communication
#
# EXPRESSION STABILITY:
#   Standard deviation of these values over time.
#   Low std = consistent, composed expression (professional)
#   High std = erratic expression (nervous, exaggerated)
# ================================================================

def compute_facial_geometry(landmarks, frame_w, frame_h):
    """
    Returns dict of mouth_openness, smile_score, brow_raise
    """
    def to_px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * frame_w, lm.y * frame_h])

    # ── Mouth ──────────────────────────────────────────────────────
    m_left  = to_px(MOUTH_LEFT)
    m_right = to_px(MOUTH_RIGHT)
    u_lip   = to_px(UPPER_LIP_C)
    l_lip   = to_px(LOWER_LIP_C)

    mouth_width    = np.linalg.norm(m_right - m_left) + 1e-6
    mouth_height   = np.linalg.norm(l_lip - u_lip)
    mouth_openness = float(mouth_height / mouth_width)

    # Smile proxy: in image coords, y=0 is TOP of image.
    # Smaller y = higher on screen.
    # When smiling: corners of mouth rise (y decreases),
    # so corners have smaller y than the lip center line.
    mouth_center_y = float((m_left[1] + m_right[1]) / 2.0)
    lip_center_y   = float((u_lip[1] + l_lip[1]) / 2.0)

    # Positive = corners ABOVE lip center = smile
    # Normalized by mouth width for scale-invariance
    smile_score = float((lip_center_y - mouth_center_y) / mouth_width)

    # ── Eyebrow raise ──────────────────────────────────────────────
    # Face height reference (nose to chin) for normalization
    nose  = to_px(NOSE_TIP_ID)
    chin  = to_px(CHIN_ID)
    face_height = np.linalg.norm(chin - nose) + 1e-6

    l_brow  = to_px(L_BROW_MID)
    r_brow  = to_px(R_BROW_MID)
    l_eye_t = to_px(L_EYE_TOP)
    r_eye_t = to_px(R_EYE_TOP)

    # Distance from eyebrow to top of eyelid, normalized by face height
    # In image: brow should be ABOVE (smaller y) than eyelid top
    # So l_eye_t[1] > l_brow[1] when brow is raised
    l_raise = float((l_eye_t[1] - l_brow[1]) / face_height)
    r_raise = float((r_eye_t[1] - r_brow[1]) / face_height)
    brow_raise = float((l_raise + r_raise) / 2.0)

    return {
        'mouth_openness': mouth_openness,
        'smile_score'   : smile_score,
        'brow_raise'    : brow_raise
    }


print("✅ Module D — Facial Geometry: defined")

# %%
# ================================================================
# MAIN VIDEO PROCESSING LOOP
# ================================================================
#
# FLOW PER FRAME:
#   1. Read frame with OpenCV
#   2. Skip if frame_index % FRAME_SKIP != 0
#   3. Convert BGR → RGB (MediaPipe requires RGB)
#   4. Run FaceMesh inference → get 478 landmarks
#   5. If no face → mark absent, append None to arrays
#   6. If face → run all 4 modules, append results
#   7. Blink state machine: track consecutive EAR < threshold
#   8. Every 50 processed frames → print progress
#
# PERFORMANCE ESTIMATE (your hardware):
#   Video: ~3120 frames at 30fps × 104s
#   Skipping every 2nd frame: ~1560 frames processed
#   MediaPipe on CPU: ~25–40ms per frame
#   Expected runtime: 40–65 seconds
# ================================================================

cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), f"Failed to open video: {VIDEO_PATH}"

# ── Video metadata ───────────────────────────────────────────────
fps          = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration_s   = total_frames / fps

print(f"Video info:")
print(f"  File     : {os.path.basename(VIDEO_PATH)}")
print(f"  FPS      : {fps:.1f}")
print(f"  Frames   : {total_frames}")
print(f"  Size     : {frame_w}×{frame_h}")
print(f"  Duration : {duration_s:.1f}s")
print(f"  Will process : ~{total_frames // FRAME_SKIP} frames\n")

# ── Camera matrix (approximate — no physical calibration) ────────
# We use focal_length ≈ frame_width as a commonly used approximation.
# For a typical webcam/phone camera this is within 20–30% of reality.
# Sufficient for relative head pose estimation.
focal_length = float(max(frame_w, frame_h))
camera_matrix = np.array([
    [focal_length, 0.0,          frame_w / 2.0],
    [0.0,          focal_length, frame_h / 2.0],
    [0.0,          0.0,          1.0          ]
], dtype=np.float64)
dist_coeffs = np.zeros((4, 1), dtype=np.float64)  # Assume no lens distortion

# ── Data collectors ──────────────────────────────────────────────
frame_data          = []
frame_timestamps    = []

all_ear_values      = []
all_yaw_values      = []
all_pitch_values    = []
all_roll_values     = []
all_gaze_ratios     = []
all_gaze_dirs       = []
all_mouth_open      = []
all_smile_scores    = []
all_brow_raises     = []

blink_counter       = 0      # Total blinks detected
ear_below_streak    = 0      # Consecutive frames with EAR below threshold
face_absent_frames  = 0
processed_frames    = 0

# ── MAIN LOOP ────────────────────────────────────────────────────
start_time = time.time()

with mp.solutions.face_mesh.FaceMesh(
    static_image_mode        = False,   # Video mode: uses tracking across frames
                                         # (faster than re-detecting every frame)
    max_num_faces            = 1,        # Only 1 speaker expected
    refine_landmarks         = True,     # CRITICAL: enables iris landmarks 468–477
                                         # WITHOUT this, gaze estimation is impossible
    min_detection_confidence = 0.5,
    min_tracking_confidence  = 0.5
) as face_mesh:

    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # ── Frame skip ────────────────────────────────────────────
        if frame_idx % FRAME_SKIP != 0:
            continue

        processed_frames += 1
        timestamp_s = round(frame_idx / fps, 3)
        frame_timestamps.append(timestamp_s)

        # ── MediaPipe inference ───────────────────────────────────
        # OpenCV reads in BGR; MediaPipe requires RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        # ══════════════════════════════════════════════════════════
        # CASE 1: No face detected
        # ══════════════════════════════════════════════════════════
        if not results.multi_face_landmarks:
            face_absent_frames += 1

            # Reset blink streak — eye not visible
            ear_below_streak = 0

            # Append None to keep all arrays aligned with timestamps
            for arr in [all_ear_values, all_yaw_values, all_pitch_values,
                        all_roll_values, all_gaze_ratios, all_mouth_open,
                        all_smile_scores, all_brow_raises]:
                arr.append(None)
            all_gaze_dirs.append(None)

            frame_data.append({
                'frame': frame_idx, 'time': timestamp_s, 'face_present': False
            })
            continue

        # ══════════════════════════════════════════════════════════
        # CASE 2: Face detected
        # ══════════════════════════════════════════════════════════
        landmarks = results.multi_face_landmarks[0].landmark

        # ── Module A: Head Pose ───────────────────────────────────
        yaw, pitch, roll = estimate_head_pose(
            landmarks, frame_w, frame_h, camera_matrix, dist_coeffs
        )
        all_yaw_values.append(yaw)
        all_pitch_values.append(pitch)
        all_roll_values.append(roll)

        # ── Module B: EAR + Blink counting ───────────────────────
        left_ear  = compute_ear(landmarks, LEFT_EYE_IDS,  frame_w, frame_h)
        right_ear = compute_ear(landmarks, RIGHT_EYE_IDS, frame_w, frame_h)
        avg_ear   = (left_ear + right_ear) / 2.0
        all_ear_values.append(avg_ear)

        # State machine: detect closed-then-open transition = 1 blink
        if avg_ear < EAR_THRESHOLD:
            ear_below_streak += 1
        else:
            if ear_below_streak >= EAR_CONSEC_FRAMES:
                blink_counter += 1
            ear_below_streak = 0   # Reset after eye opens

        # ── Module C: Gaze ───────────────────────────────────────
        gaze_ratio, gaze_dir = compute_gaze_ratio(landmarks, frame_w, frame_h)
        all_gaze_ratios.append(gaze_ratio)
        all_gaze_dirs.append(gaze_dir)

        # ── Module D: Facial Geometry ────────────────────────────
        geo = compute_facial_geometry(landmarks, frame_w, frame_h)
        all_mouth_open.append(geo['mouth_openness'])
        all_smile_scores.append(geo['smile_score'])
        all_brow_raises.append(geo['brow_raise'])

        # ── Store frame record ────────────────────────────────────
        frame_data.append({
            'frame'         : frame_idx,
            'time'          : timestamp_s,
            'face_present'  : True,
            'ear'           : round(avg_ear, 4),
            'yaw'           : round(yaw, 2)   if yaw   is not None else None,
            'pitch'         : round(pitch, 2) if pitch is not None else None,
            'roll'          : round(roll, 2)  if roll  is not None else None,
            'gaze_ratio'    : round(gaze_ratio, 4),
            'gaze_direction': gaze_dir,
            'mouth_openness': round(geo['mouth_openness'], 4),
            'smile_score'   : round(geo['smile_score'],    4),
            'brow_raise'    : round(geo['brow_raise'],     4),
        })

        # ── Progress print ────────────────────────────────────────
        if processed_frames % 50 == 0:
            elapsed = time.time() - start_time
            pct     = (frame_idx / total_frames) * 100
            absent_pct = (face_absent_frames / processed_frames) * 100
            print(f"  [{pct:5.1f}%] frame {frame_idx:4d}/{total_frames} | "
                  f"absent: {absent_pct:.0f}% | blinks: {blink_counter} | "
                  f"{elapsed:.0f}s elapsed")

cap.release()

# ── Final counts ─────────────────────────────────────────────────
elapsed_total       = time.time() - start_time
face_present_frames = processed_frames - face_absent_frames
presence_pct        = (face_present_frames / processed_frames * 100) if processed_frames > 0 else 0.0

print(f"\n{'='*55}")
print(f"✅ Video processing complete in {elapsed_total:.1f}s")
print(f"   Frames processed : {processed_frames}")
print(f"   Face present     : {face_present_frames}  ({presence_pct:.1f}%)")
print(f"   Face absent      : {face_absent_frames}")
print(f"   Blinks detected  : {blink_counter}")
print(f"{'='*55}")

# %%
 # ================================================================
# CELL 9 — ANALYSIS AND SCORING
# ================================================================

from numpy.lib.stride_tricks import sliding_window_view

def clean(lst):
    return [x for x in lst if x is not None]

# ── 1. PRESENCE ──────────────────────────────────────────────────
presence_score = round(presence_pct, 1)

# ── 2. BLINK ANALYSIS ────────────────────────────────────────────
video_duration_min = duration_s / 60.0
blinks_per_minute  = round(blink_counter / video_duration_min, 1) if video_duration_min > 0 else 0.0

if blinks_per_minute < 6:
    blink_status = "very_low — possible stiff/fixed gaze or detection miss"
elif blinks_per_minute < 12:
    blink_status = "below_normal — concentrated but possibly tense"
elif blinks_per_minute <= 20:
    blink_status = "normal — relaxed and attentive"
elif blinks_per_minute <= 28:
    blink_status = "elevated — mild stress or dry environment"
else:
    blink_status = "high — possible anxiety or detection noise"

# ── 3. HEAD POSE ─────────────────────────────────────────────────
yaw_c   = clean(all_yaw_values)
pitch_c = clean(all_pitch_values)
roll_c  = clean(all_roll_values)

if yaw_c:
    mean_yaw   = float(np.mean(yaw_c))
    std_yaw    = float(np.std(yaw_c))
    mean_pitch = float(np.mean(pitch_c))
    std_pitch  = float(np.std(pitch_c))
    mean_roll  = float(np.mean(roll_c))
    std_roll   = float(np.std(roll_c))

    # ── NORMALIZED HEAD POSE SCORING ──────────────────────────────
    # Problem: absolute pitch is biased by camera placement angle.
    # A phone held below face level will always show pitch ≈ -15° to -25°
    # even when the person is perfectly "forward-facing" for their setup.
    #
    # Solution: normalize each frame's yaw and pitch relative to the
    # video's own mean. This treats the average position in this video
    # as the "neutral forward" baseline.
    #
    # What we're actually measuring:
    #   "How much does the head DEVIATE from its own resting position?"
    # This is the correct signal for interview assessment regardless of
    # camera angle.

    pitch_baseline = mean_pitch   # video's own neutral pitch
    yaw_baseline   = mean_yaw     # video's own neutral yaw (usually ~0)

    fwd_count = sum(
        1 for y, p in zip(yaw_c, pitch_c)
        if abs(y - yaw_baseline)   <= YAW_THRESHOLD
        and abs(p - pitch_baseline) <= PITCH_THRESHOLD
    )
    head_fwd_pct = round(fwd_count / len(yaw_c) * 100, 1)

    # Also compute: how much does the head MOVE overall?
    # High std = lots of head movement = fidgeting or emphasis
    # Low std  = stable, composed presence
    head_movement_score = round(
        max(0.0, min(100.0, 100.0 - ((std_yaw + std_pitch) / 20.0) * 100)), 1
    )
else:
    mean_yaw = std_yaw = mean_pitch = std_pitch = mean_roll = std_roll = 0.0
    head_fwd_pct = 0.0
    head_movement_score = 0.0

# Combined head pose score:
# 70% weight on forward-facing (stability around baseline)
# 30% weight on movement score (how much head swings overall)
head_pose_score = round(0.70 * head_fwd_pct + 0.30 * head_movement_score, 1)

# ── 4. HEAD NOD DETECTION ────────────────────────────────────────
# Nod = periodic pitch valley (head dips down then recovers)
# We smooth pitch first, then find valleys using find_peaks on inverted signal.
# HONEST LABEL: cannot distinguish listening-nod vs speech-emphasis nod.

if len(pitch_c) > 10:
    pitch_arr = np.array(pitch_c)

    window = 5
    if len(pitch_arr) >= window:
        pitch_smooth = np.convolve(pitch_arr, np.ones(window) / window, mode='valid')
    else:
        pitch_smooth = pitch_arr

    # find_peaks on -pitch_smooth → finds valleys (downward dips = nod down)
    # distance=8  → nods must be at least 8 processed-frames apart (~0.5s)
    # prominence=3 → pitch must dip at least 3° to count as intentional
    nod_peaks, _ = find_peaks(
        -pitch_smooth,
        distance   = 8,
        prominence = 3.0
    )

    nod_count       = len(nod_peaks)
    nods_per_minute = round(nod_count / video_duration_min, 1) if video_duration_min > 0 else 0.0

    if nods_per_minute < 2:
        nod_interpretation = "minimal — low nonverbal engagement signals"
    elif nods_per_minute < 6:
        nod_interpretation = "moderate — some engagement nods present"
    elif nods_per_minute < 12:
        nod_interpretation = "active — good nonverbal engagement"
    else:
        nod_interpretation = "very frequent — possibly nervous or emphatic"
else:
    nod_count       = 0
    nods_per_minute = 0.0
    nod_interpretation = "insufficient data"

# ── 5. GAZE ANALYSIS ─────────────────────────────────────────────
gaze_c = clean(all_gaze_ratios)

if gaze_c:
    center_count    = sum(1 for g in gaze_c if GAZE_CENTER_LOW <= g <= GAZE_CENTER_HIGH)
    left_count      = sum(1 for g in gaze_c if g < GAZE_CENTER_LOW)
    right_count     = sum(1 for g in gaze_c if g > GAZE_CENTER_HIGH)
    total_g         = len(gaze_c)
    gaze_center_pct = round(center_count / total_g * 100, 1)
    gaze_left_pct   = round(left_count   / total_g * 100, 1)
    gaze_right_pct  = round(right_count  / total_g * 100, 1)
    mean_gaze_ratio = round(float(np.mean(gaze_c)), 4)
else:
    gaze_center_pct = gaze_left_pct = gaze_right_pct = 0.0
    mean_gaze_ratio = 0.5

# ── 6. FACIAL GEOMETRY ───────────────────────────────────────────
mouth_c = clean(all_mouth_open)
smile_c = clean(all_smile_scores)
brow_c  = clean(all_brow_raises)

if mouth_c:
    mean_mouth = round(float(np.mean(mouth_c)), 4)
    mean_smile = round(float(np.mean(smile_c)), 4)
    mean_brow  = round(float(np.mean(brow_c)),  4)

    SMILE_THRESH = 0.02
    smile_pct    = round(
        sum(1 for s in smile_c if s > SMILE_THRESH) / len(smile_c) * 100, 1
    )

    # FIXED formula — mouth excluded from stability (mouth moves from speech, not nerves)
    # Only smile variance and brow variance reflect involuntary expression instability
    expr_stability_std = float(np.std(smile_c)) + float(np.std(brow_c))
    expr_stability     = round(
        max(0.0, min(100.0, 100.0 - (expr_stability_std / 0.10) * 100)), 1
    )
else:
    mean_mouth = mean_smile = mean_brow = 0.0
    smile_pct  = expr_stability = 0.0

# ── PRINT SUMMARY ────────────────────────────────────────────────
print("=" * 58)
print("  VIDEO ANALYSIS — RESULTS SUMMARY")
print("=" * 58)

print(f"\n📍 FACE PRESENCE")
print(f"   Presence score         : {presence_score}%")
print(f"   Absent frames          : {face_absent_frames}/{processed_frames}")

print(f"\n👁  BLINK DETECTION")
print(f"   Total blinks           : {blink_counter}")
print(f"   Blinks/min             : {blinks_per_minute}")
print(f"   Status                 : {blink_status}")

print(f"\n🧭 HEAD POSE")
print(f"   Mean yaw               : {mean_yaw:.1f}°")
print(f"   Mean pitch             : {mean_pitch:.1f}°  (camera baseline)")
print(f"   Yaw std deviation      : {std_yaw:.1f}°")
print(f"   Pitch std deviation    : {std_pitch:.1f}°")
print(f"   Forward-facing (norm.) : {head_fwd_pct}%")
print(f"   Head movement score    : {head_movement_score}/100")
print(f"   Head Pose Score        : {head_pose_score}/100")

print(f"\n🫡 HEAD NOD  ⚠️ proxy — cannot distinguish listening vs emphasis")
print(f"   Total nods detected    : {nod_count}")
print(f"   Nods/min               : {nods_per_minute}")
print(f"   Interpretation         : {nod_interpretation}")

print(f"\n👁  GAZE DIRECTION  ⚠️ proxy only — NOT true eye tracking")
print(f"   Center gaze            : {gaze_center_pct}%")
print(f"   Looking left           : {gaze_left_pct}%")
print(f"   Looking right          : {gaze_right_pct}%")
print(f"   Mean iris ratio        : {mean_gaze_ratio:.3f}  (0.5 = center)")

print(f"\n😐 FACIAL GEOMETRY")
print(f"   Mean mouth openness    : {mean_mouth:.3f}")
print(f"   Smile presence         : {smile_pct}%")
print(f"   Expression stability   : {expr_stability}/100")
print(f"   Mean brow raise        : {mean_brow:.4f}")

# %%
# ================================================================
# VIDEO DASHBOARD — VISUALIZATION
# ================================================================

fig = plt.figure(figsize=(20, 13), facecolor='#0d0d1a')
fig.suptitle(
    'Phase 3  —  Video Analysis Dashboard\nAI Interview Analyzer',
    fontsize=17, fontweight='bold', color='white', y=0.99
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.35)

# ── Color palette ─────────────────────────────────────────────
DARK   = '#1a1a2e'
GRID   = '#2a2a3e'
TEXT   = '#e0e0e0'
BLUE   = '#4fc3f7'
GREEN  = '#66bb6a'
ORANGE = '#ffa726'
RED    = '#ef5350'
PURPLE = '#ab47bc'
TEAL   = '#26c6da'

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

# Build valid-time arrays (filter out None-timestamped frames)
valid_t   = [frame_timestamps[i] for i, v in enumerate(all_ear_values) if v is not None]
ear_valid = [v for v in all_ear_values if v is not None]
yaw_plot  = [v if v is not None else np.nan for v in all_yaw_values]
pit_plot  = [v if v is not None else np.nan for v in all_pitch_values]
gaze_plot = [v if v is not None else np.nan for v in all_gaze_ratios]
smil_plot = [v if v is not None else np.nan for v in all_smile_scores]
mout_plot = [v if v is not None else np.nan for v in all_mouth_open]

# ── Plot 1: EAR with blink zones ─────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(valid_t, ear_valid, color=BLUE, linewidth=0.9, label='EAR')
ax1.axhline(EAR_THRESHOLD, color=RED, linewidth=1.3, linestyle='--',
            label=f'Blink threshold ({EAR_THRESHOLD})')
ax1.fill_between(valid_t, ear_valid, EAR_THRESHOLD,
                  where=[e < EAR_THRESHOLD for e in ear_valid],
                  color=RED, alpha=0.35, label='Blink regions')
style_ax(ax1, 'Eye Aspect Ratio (EAR)  —  Blink Detection',
         'Time (s)', 'EAR value', ylim=(0, 0.5))
ax1.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT, loc='upper right')

# ── Plot 2: Blink stats ───────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.set_facecolor(DARK)
ax2.set_title('Blink Rate', color=TEXT, fontsize=10, fontweight='bold')

# Simple horizontal bar showing blinks/min vs normal range
bpm_color = GREEN if 12 <= blinks_per_minute <= 20 else ORANGE
ax2.barh(['Detected'], [blinks_per_minute], color=bpm_color, height=0.4)
ax2.axvline(12, color=GREEN, linestyle='--', linewidth=1.2, alpha=0.7, label='Normal min (12)')
ax2.axvline(20, color=GREEN, linestyle='--', linewidth=1.2, alpha=0.7, label='Normal max (20)')
ax2.set_xlim(0, max(30, blinks_per_minute + 5))
ax2.set_xlabel('Blinks/minute', color=TEXT, fontsize=8)
ax2.tick_params(colors=TEXT, labelsize=8)
for sp in ax2.spines.values(): sp.set_color(GRID)
ax2.grid(True, color=GRID, linewidth=0.5, alpha=0.7, axis='x')
ax2.text(blinks_per_minute + 0.5, 0, f'{blinks_per_minute}/min',
         va='center', color=TEXT, fontsize=10, fontweight='bold')
ax2.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

# ── Plot 3: Head yaw over time ────────────────────────────────
ax3 = fig.add_subplot(gs[1, :2])
ax3.plot(frame_timestamps, yaw_plot, color=ORANGE, linewidth=0.9, label='Yaw (°)')
ax3.axhline(0, color='white', linewidth=0.6, alpha=0.4)
ax3.axhline( YAW_THRESHOLD, color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
ax3.axhline(-YAW_THRESHOLD, color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
ax3.fill_between(frame_timestamps, -YAW_THRESHOLD, YAW_THRESHOLD,
                  color=GREEN, alpha=0.07, label=f'Forward zone (±{YAW_THRESHOLD}°)')
style_ax(ax3, 'Head Yaw Over Time  (Left ← 0 → Right)',
         'Time (s)', 'Yaw (degrees)')
ax3.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

# ── Plot 4: Score bar chart ────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
cats   = ['Presence', 'Head\nPose', 'Center\nGaze', 'Expression\nStability']
scores = [presence_score, head_pose_score, gaze_center_pct, expr_stability]
bcols  = [GREEN if s >= 70 else ORANGE if s >= 50 else RED for s in scores]
bars   = ax4.bar(cats, scores, color=bcols, width=0.5, edgecolor='none')
ax4.axhline(70, color='white', linewidth=0.9, linestyle='--', alpha=0.5)
ax4.set_ylim(0, 115)
for bar, score in zip(bars, scores):
    ax4.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 2,
             f'{score:.0f}',
             ha='center', va='bottom', color=TEXT, fontsize=9, fontweight='bold')
style_ax(ax4, 'Video Metric Scores', '', 'Score / %')

# ── Plot 5: Gaze ratio over time ──────────────────────────────
ax5 = fig.add_subplot(gs[2, :2])
ax5.plot(frame_timestamps, gaze_plot, color=PURPLE, linewidth=0.9, label='Iris ratio')
ax5.axhline(0.5, color='white', linewidth=0.6, alpha=0.5, linestyle='-')
ax5.axhline(GAZE_CENTER_LOW,  color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
ax5.axhline(GAZE_CENTER_HIGH, color=RED, linewidth=1.0, linestyle='--', alpha=0.7)
ax5.fill_between(frame_timestamps, GAZE_CENTER_LOW, GAZE_CENTER_HIGH,
                  color=GREEN, alpha=0.08, label='Eye-contact zone')
style_ax(ax5, 'Gaze Direction Proxy  ⚠️  Iris position only — NOT verified eye tracking',
         'Time (s)', 'Iris ratio (0.5 = center)', ylim=(0, 1))
ax5.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

# ── Plot 6: Mouth + smile ─────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 2])
ax6.plot(frame_timestamps, mout_plot, color=TEAL,  linewidth=0.8, label='Mouth open')
ax6.plot(frame_timestamps, smil_plot, color=GREEN, linewidth=0.8, label='Smile proxy', alpha=0.85)
ax6.axhline(0, color='white', linewidth=0.4, alpha=0.3)
style_ax(ax6, 'Facial Geometry  —  Mouth & Smile', 'Time (s)', 'Geometric value')
ax6.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

plt.savefig(VIDEO_DASHBOARD, dpi=150, bbox_inches='tight', facecolor='#0d0d1a')
plt.show()
print(f"\n✅ Dashboard saved → {VIDEO_DASHBOARD}")

# %%
# ================================================================
# SAVE video_results.json
# ================================================================

video_results = {
    "phase": "3 — Video Pipeline",
    "video_file": os.path.basename(VIDEO_PATH),

    "video_metadata": {
        "fps"             : round(fps, 2),
        "total_frames"    : total_frames,
        "duration_seconds": round(duration_s, 2),
        "resolution"      : f"{frame_w}x{frame_h}",
        "frames_processed": processed_frames,
        "frame_skip"      : FRAME_SKIP
    },

    "face_presence": {
        "face_present_frames" : face_present_frames,
        "face_absent_frames"  : face_absent_frames,
        "presence_percentage" : presence_score,
        "presence_score_100"  : presence_score
    },

    "blink_detection": {
        "total_blinks"     : blink_counter,
        "blinks_per_minute": blinks_per_minute,
        "ear_threshold"    : EAR_THRESHOLD,
        "consec_frames_req": EAR_CONSEC_FRAMES,
        "status"           : blink_status,
        "normal_range"     : "12–20 blinks/min"
    },

    "head_pose": {
        "mean_yaw_deg"       : round(mean_yaw,   2),
        "mean_pitch_deg"     : round(mean_pitch, 2),
        "mean_roll_deg"      : round(mean_roll,  2),
        "std_yaw_deg"        : round(std_yaw,    2),
        "std_pitch_deg"      : round(std_pitch,  2),
        "forward_facing_pct" : head_fwd_pct,
        "head_pose_score_100": head_pose_score,
        "thresholds"         : {
            "yaw_limit_deg"  : YAW_THRESHOLD,
            "pitch_limit_deg": PITCH_THRESHOLD
        }
    },

    "gaze_estimation": {
        "method"           : "iris_position_ratio",
        "HONEST_WARNING"   : "This is NOT true gaze tracking. It measures iris center position relative to eye corners. Suitable as a proxy signal only.",
        "center_gaze_pct"  : gaze_center_pct,
        "left_gaze_pct"    : gaze_left_pct,
        "right_gaze_pct"   : gaze_right_pct,
        "mean_iris_ratio"  : mean_gaze_ratio,
        "center_zone"      : f"{GAZE_CENTER_LOW}–{GAZE_CENTER_HIGH}"
    },

    "facial_geometry": {
        "method"               : "mediapipe_landmark_distances",
        "mean_mouth_openness"  : mean_mouth,
        "smile_presence_pct"   : smile_pct,
        "mean_smile_score"     : mean_smile,
        "mean_brow_raise"      : mean_brow,
        "expression_stability" : expr_stability,
        "smile_threshold_used" : 0.02
    },
    "head_nod": {
    "method"         : "pitch_valley_detection",
    "HONEST_WARNING" : "Cannot distinguish listening-nods from speech-emphasis nods. Proxy signal only.",
    "total_nods"     : nod_count,
    "nods_per_minute": nods_per_minute,
    "interpretation" : nod_interpretation
    },

    "honest_limitations": [
        "Head pose uses a generic 3D face model (not your actual face geometry) — angles are relative estimates, not absolute",
        "Gaze ratio measures iris displacement within eye corners only — NOT scientifically verified eye-tracking accuracy",
        "Blink count may include noise from rapid head movements or lighting flicker",
        "Expression scores are geometric proxies — no emotion classification is attempted or claimed",
        "All metrics degrade in low lighting, extreme head angles (>45°), or when face is partially occluded",
        "Absence of face detection does not necessarily mean person left — could be looking completely to the side"
    ]
}

with open(VIDEO_RESULTS_PATH, 'w') as f:
    json.dump(video_results, f, indent=2)

print(f"✅ Results saved → {VIDEO_RESULTS_PATH}")

# ── Final summary print ───────────────────────────────────────────
print("\n" + "=" * 58)
print("  PHASE 3 — COMPLETE SUMMARY")
print("=" * 58)
print(f"  Presence Score     : {presence_score}/100")
print(f"  Head Pose Score    : {head_pose_score}/100  ({head_fwd_pct}% forward-facing)")
print(f"  Center Gaze        : {gaze_center_pct}%  (proxy)")
print(f"  Smile Presence     : {smile_pct}%")
print(f"  Expression Stability: {expr_stability}/100")
print(f"  Blink Rate         : {blinks_per_minute}/min  [{blink_status}]")
print("=" * 58)
print(f"\n  Output files:")
print(f"    {VIDEO_RESULTS_PATH}")
print(f"    {VIDEO_DASHBOARD}")
print("\n✅ Phase 3 — Video Pipeline COMPLETE")
print("   Next → Phase 4: Scoring Engine (combines audio + NLP + video)")


