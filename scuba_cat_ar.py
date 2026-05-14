#!/usr/bin/env python3
"""
🐱🤿 SCUBA CAT AR - Dab to Summon the Scuba Cat!
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import sys
import time
import numpy as np
from PIL import Image

# ─────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────
GIF_URL         = "https://media.tenor.com/dOFPlCKVy8kAAAAC/scuba-cat-cat.gif"
GIF_PATH        = "scuba_cat.gif"
MODEL_URL       = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
MODEL_PATH      = "pose_landmarker.task"
OVERLAY_SIZE    = (280, 280)
OVERLAY_X_RATIO = 0.5
OVERLAY_Y_RATIO = 0.25
TRIGGER_HOLD    = 0.5
COOLDOWN        = 0.8

COLOR_ACTIVE   = (0, 255, 180)
COLOR_INACTIVE = (80, 80, 80)
COLOR_TEXT     = (255, 255, 255)
COLOR_WARNING  = (0, 180, 255)
COLOR_TITLE    = (0, 220, 255)

# ─────────────────────────────────────────
#  DOWNLOAD ASSETS
# ─────────────────────────────────────────
def download_gif():
    if not os.path.exists(GIF_PATH):
        print("🐱 Downloading Scuba Cat GIF...")
        try:
            urllib.request.urlretrieve(GIF_URL, GIF_PATH)
            print("✅ GIF downloaded!")
        except Exception as e:
            print(f"⚠️  Could not download GIF: {e}")
            return False
    return True

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("🤖 Downloading Pose Landmarker model...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("✅ Model downloaded!")
        except Exception as e:
            print(f"⚠️  Could not download model: {e}")
            return False
    return True

# Mocking the old mp.solutions.pose structure for compatibility
class PoseLandmark:
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24

class mp_pose_mock:
    PoseLandmark = PoseLandmark

# ─────────────────────────────────────────
#  LOAD GIF FRAMES
# ─────────────────────────────────────────
def load_gif_frames(path):
    frames_raw = []
    durations = []
    try:
        gif = Image.open(path)
        while True:
            frames_raw.append(gif.convert("RGBA"))
            durations.append(gif.info.get("duration", 80))
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass
    return frames_raw, durations

def get_resized_frames(frames_raw, size):
    return [np.array(f.resize(size, Image.LANCZOS)) for f in frames_raw]

# ─────────────────────────────────────────
#  OVERLAY GIF FRAME
# ─────────────────────────────────────────
def overlay_gif_frame(bg, gif_frame, x, y):
    h, w = gif_frame.shape[:2]
    bh, bw = bg.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x+w, bw), min(y+h, bh)
    gx1, gy1 = x1-x, y1-y
    gx2, gy2 = gx1+(x2-x1), gy1+(y2-y1)
    if x2 <= x1 or y2 <= y1:
        return bg
    gif_region = gif_frame[gy1:gy2, gx1:gx2]
    bg_region  = bg[y1:y2, x1:x2]
    rgb   = gif_region[..., :3][..., ::-1]
    alpha = gif_region[..., 3:4] / 255.0
    bg[y1:y2, x1:x2] = (rgb * alpha + bg_region * (1 - alpha)).astype(np.uint8)
    return bg

# ─────────────────────────────────────────
#  DAB DETECTION
#  Left dab:  left wrist above nose, right wrist near left elbow
#  Right dab: right wrist above nose, left wrist near right elbow
# ─────────────────────────────────────────
def detect_dab(lm, mp_pose):
    PL = mp_pose.PoseLandmark

    nose      = lm[PL.NOSE]
    l_wrist   = lm[PL.LEFT_WRIST]
    r_wrist   = lm[PL.RIGHT_WRIST]
    l_elbow   = lm[PL.LEFT_ELBOW]
    r_elbow   = lm[PL.RIGHT_ELBOW]
    l_shoulder = lm[PL.LEFT_SHOULDER]
    r_shoulder = lm[PL.RIGHT_SHOULDER]

    # ── LEFT DAB ──
    # Left wrist raised above nose
    l_wrist_high = l_wrist.y < nose.y - 0.05
    # Right wrist is near/across the left upper arm (between left shoulder and left elbow x range)
    r_wrist_across = (r_wrist.x < l_shoulder.x + 0.05) and (r_wrist.y < l_shoulder.y + 0.15)
    # Right elbow should be bent (not extended outward)
    r_bent = r_wrist.x > r_elbow.x - 0.05  # wrist not far left of elbow (mirrored)
    left_dab = l_wrist_high and r_wrist_across and r_bent

    # ── RIGHT DAB ──
    # Right wrist raised above nose
    r_wrist_high = r_wrist.y < nose.y - 0.05
    # Left wrist is near/across the right upper arm
    l_wrist_across = (l_wrist.x > r_shoulder.x - 0.05) and (l_wrist.y < r_shoulder.y + 0.15)
    # Left elbow bent
    l_bent = l_wrist.x < l_elbow.x + 0.05
    right_dab = r_wrist_high and l_wrist_across and l_bent

    dabbing   = left_dab or right_dab
    dab_side  = "LEFT" if left_dab else ("RIGHT" if right_dab else None)

    # Status labels for HUD
    if left_dab or (l_wrist_high and not dabbing):
        label_l = "UP ✓" if l_wrist_high else "raise left..."
    else:
        label_l = "UP ✓" if l_wrist_high else "raise arm..."

    if right_dab or (r_wrist_high and not dabbing):
        label_r = "UP ✓" if r_wrist_high else "raise right..."
    else:
        label_r = "across ✓" if r_wrist_across else "tuck arm..."

    return dabbing, dab_side, label_l, label_r

# ─────────────────────────────────────────
#  DRAW HELPERS
# ─────────────────────────────────────────
def draw_panel(frame, x, y, w, h, color=(0,0,0), alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x,y), (x+w,y+h), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

def draw_skeleton(frame, landmarks, mp_pose):
    h, w = frame.shape[:2]
    PL = mp_pose.PoseLandmark
    connections = [
        (PL.LEFT_SHOULDER,  PL.LEFT_ELBOW),
        (PL.LEFT_ELBOW,     PL.LEFT_WRIST),
        (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW),
        (PL.RIGHT_ELBOW,    PL.RIGHT_WRIST),
        (PL.LEFT_SHOULDER,  PL.RIGHT_SHOULDER),
        (PL.LEFT_SHOULDER,  PL.LEFT_HIP),
        (PL.RIGHT_SHOULDER, PL.RIGHT_HIP),
        (PL.NOSE,           PL.LEFT_SHOULDER),
        (PL.NOSE,           PL.RIGHT_SHOULDER),
    ]
    for a, b in connections:
        la, lb = landmarks[a], landmarks[b]
        if la.visibility > 0.4 and lb.visibility > 0.4:
            cv2.line(frame,
                     (int(la.x*w), int(la.y*h)),
                     (int(lb.x*w), int(lb.y*h)),
                     (0, 200, 160), 2)
    key_points = [PL.NOSE, PL.LEFT_SHOULDER, PL.RIGHT_SHOULDER,
                  PL.LEFT_ELBOW, PL.RIGHT_ELBOW,
                  PL.LEFT_WRIST, PL.RIGHT_WRIST,
                  PL.LEFT_HIP,   PL.RIGHT_HIP]
    for idx in key_points:
        lm = landmarks[idx]
        if lm.visibility > 0.4:
            cx, cy = int(lm.x*w), int(lm.y*h)
            cv2.circle(frame, (cx,cy), 6, COLOR_ACTIVE, -1)
            cv2.circle(frame, (cx,cy), 6, COLOR_TEXT, 1)

def draw_hud(frame, label_l, label_r, l_active, r_active, progress, dab_side):
    fh, fw = frame.shape[:2]
    pad = 18

    # Arm boxes
    for side, label, active, px in [
        ("LEFT",  label_l, l_active, pad),
        ("RIGHT", label_r, r_active, fw-pad-145)
    ]:
        c = COLOR_ACTIVE if active else COLOR_INACTIVE
        draw_panel(frame, px, pad, 145, 52, (0,0,0), 0.5)
        cv2.rectangle(frame, (px, pad), (px+145, pad+52), c, 2)
        cv2.putText(frame, f"{side} ARM", (px+10, pad+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        cv2.putText(frame, label, (px+10, pad+44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, c, 1)

    # Gesture hint box (centre bottom)
    hint = "DAB to summon the Scuba Cat!  (left or right)  |  Q to quit"
    draw_panel(frame, 0, fh-36, fw, 36, (0,0,0), 0.6)
    cv2.putText(frame, hint, (16, fh-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────
def main():
    print("\n🐱🤿  SCUBA CAT AR  -  DAB EDITION  🤿🐱")
    print("=" * 44)
    print("Gesture: DAB (left or right)")
    print("Raise one arm high & tuck the other across your face!")
    print("Press Q to quit.\n")

    has_gif = download_gif()
    has_model = download_model()
    
    gif_frames_raw, gif_durations = [], []
    gif_frames_main = []
    gif_frames_side = []
    
    if has_gif:
        print("🎞️  Loading GIF frames...")
        gif_frames_raw, gif_durations = load_gif_frames(GIF_PATH)
        
        # Pre-resize frames for performance
        main_size = OVERLAY_SIZE
        side_size = (int(main_size[0] * 0.7), int(main_size[1] * 0.7))
        
        gif_frames_main = get_resized_frames(gif_frames_raw, main_size)
        gif_frames_side = get_resized_frames(gif_frames_raw, side_size)
        
        print(f"✅  {len(gif_frames_main)} frames loaded and resized.\n")

    if not has_model:
        print("❌  Could not load model. Exiting.")
        sys.exit(1)
    
    # ... (rest of main initialization)

    # Initialize MediaPipe Tasks Pose Landmarker
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )
    detector = vision.PoseLandmarker.create_from_options(options)
    mp_pose = mp_pose_mock

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌  Could not open webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("📷  Webcam started. Strike a DAB!\n")

    gif_frame_idx   = 0
    gif_timer       = time.time()
    cat_active      = False
    dab_since       = None
    last_trigger    = 0
    blink_timer     = time.time()
    blink_state     = True
    current_dab_side = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)
        fh, fw  = frame.shape[:2]
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # New Tasks API usage
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)

        dabbing   = False
        dab_side  = None
        label_l   = "raise arm..."
        label_r   = "tuck arm..."
        progress  = 0.0
        l_active  = False
        r_active  = False

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]
            draw_skeleton(frame, lm, mp_pose)

            dabbing, dab_side, label_l, label_r = detect_dab(lm, mp_pose)

            PL = mp_pose.PoseLandmark
            l_active = lm[PL.LEFT_WRIST].y  < lm[PL.NOSE].y - 0.05
            r_active = lm[PL.RIGHT_WRIST].y < lm[PL.NOSE].y - 0.05

            if dabbing:
                cat_active       = True
                current_dab_side = dab_side
            else:
                cat_active = False

        # ── GIF overlay ──
        if cat_active and gif_frames_main:
            now = time.time()
            dur = gif_durations[gif_frame_idx] / 1000.0
            if now - gif_timer >= dur:
                gif_frame_idx = (gif_frame_idx + 1) % len(gif_frames_main)
                gif_timer = now
            
            # Center Cat
            cx = int(fw * 0.5) - gif_frames_main[0].shape[1] // 2
            cy = int(fh * 0.25) - gif_frames_main[0].shape[0] // 2
            frame = overlay_gif_frame(frame, gif_frames_main[gif_frame_idx], cx, cy)
            
            # Left Cat (Smaller)
            lx = int(fw * 0.25) - gif_frames_side[0].shape[1] // 2
            ly = int(fh * 0.35) - gif_frames_side[0].shape[0] // 2
            frame = overlay_gif_frame(frame, gif_frames_side[gif_frame_idx], lx, ly)
            
            # Right Cat (Smaller)
            rx = int(fw * 0.75) - gif_frames_side[0].shape[1] // 2
            ry = int(fh * 0.35) - gif_frames_side[0].shape[0] // 2
            frame = overlay_gif_frame(frame, gif_frames_side[gif_frame_idx], rx, ry)
        else:
            gif_frame_idx = 0

        draw_hud(frame, label_l, label_r, l_active, r_active, 0, dab_side)

        cv2.imshow("🐱 Scuba Cat AR  -  DAB Edition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 The Scuba Cat dabs goodbye!")

if __name__ == "__main__":
    main()
