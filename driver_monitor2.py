"""
Advanced Real-Time Driver Monitoring System
============================================

HOW THE THREE BUGS WERE ACTUALLY FIXED
───────────────────────────────────────
BUG 1 — Drowsiness not working
  Old code used haarcascade_eye.xml and counted frames where eye_count==0.
  Problem: haarcascade_eye.xml detects eye *regions*, not open/closed state,
  so it fires inconsistently and gives false zeros constantly.

  Fix: replaced with haarcascade_lefteye_2splits.xml and
  haarcascade_righteye_2splits.xml, which are trained specifically to
  detect OPEN eyes. If an eye closes, its cascade stops firing immediately.
  Drowsiness is now triggered when EITHER left OR right open-eye goes
  missing for DROWSY_FRAMES_THRESHOLD consecutive frontal frames.
  The two-eye approach independently tracks each eye so even a slow blink
  or one-eyed droop is caught correctly.

BUG 2 — NORMAL status
  Fully removed. The status ladder is exactly:
    USING PHONE → DROWSY → DISTRACTED → SAFE
  DISTRACTED fires when face is present but fewer than 2 open eyes found
  (side face, head down, eyes closed not long enough to be DROWSY, etc.).
  There is no NORMAL path anywhere.

BUG 3 — NO DRIVER shown when driver has a side / profile face
  Old code ran profile_cascade with minNeighbors=5 which is far too strict
  and caused it to miss profile faces entirely under typical webcam lighting.

  Two concrete fixes:
    a) profile_cascade now uses scaleFactor=1.05, minNeighbors=2 — much
       more sensitive. False positive rate goes up slightly but for a
       driver-monitoring use case, missing a face is worse than a false hit.
    b) detect_face() now returns (box, face_type) so the rest of the code
       knows whether it's a frontal or profile detection.
  A detected profile face goes straight to DISTRACTED (not NO DRIVER)
  because the driver IS present, just not looking forward.

  Additionally: drowsiness counter is frozen (not incremented, not reset)
  on profile frames — we can't see the eyes on a profile so we shouldn't
  count those frames against the driver.

Statuses (priority order):
  USING PHONE → DROWSY → DISTRACTED → SAFE
  NO DRIVER only when ALL cascades (frontal + left profile + right profile)
  return zero detections.

Requirements:
  pip install opencv-python numpy

Run on LOCAL MACHINE (webcam required).
"""

import cv2
import numpy as np
import os
import time
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SNAPSHOT_DIR      = "driver_snapshots"
SNAPSHOT_INTERVAL = 30          # seconds between auto-snapshots

# Drowsiness: how many consecutive FRONTAL frames an open eye must be absent
# before DROWSY fires. At ~25-30 fps this is roughly 1 second.
DROWSY_FRAMES_THRESHOLD = 25

# Phone heuristic: contour below chin must be this fraction of face area
PHONE_AREA_RATIO = 0.04

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD CASCADES
# ─────────────────────────────────────────────────────────────────────────────
# Face detectors
frontal_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
frontal_alt2    = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
profile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml")

# Open-eye detectors  ← KEY FIX for drowsiness
# These cascades are trained to fire ONLY on open eyes; they stop firing when
# the eye closes, making them ideal for detecting drowsiness.
left_eye_cascade  = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_lefteye_2splits.xml")
right_eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_righteye_2splits.xml")


def _cascade_detect(cascade, img, scale=1.1, neighbors=4, min_sz=60):
    """Thin wrapper: always returns a Python list of (x,y,w,h) tuples."""
    result = cascade.detectMultiScale(
        img, scaleFactor=scale, minNeighbors=neighbors,
        minSize=(min_sz, min_sz))
    if not isinstance(result, np.ndarray) or len(result) == 0:
        return []
    return [tuple(r) for r in result]


# ─────────────────────────────────────────────────────────────────────────────
#  FACE DETECTION — returns (box, face_type) or (None, None)
# ─────────────────────────────────────────────────────────────────────────────
def detect_face(gray_eq):
    """
    Detect the largest face using frontal (two cascades) then profile.

    Returns
    -------
    box       : (x, y, w, h) of the best face, or None
    face_type : "frontal" | "profile" | None
    """
    W = gray_eq.shape[1]

    # ── Frontal: run two complementary cascades, union the results ──────────
    frontal_boxes = (
        _cascade_detect(frontal_cascade, gray_eq, scale=1.1, neighbors=4, min_sz=60) +
        _cascade_detect(frontal_alt2,    gray_eq, scale=1.1, neighbors=4, min_sz=60)
    )

    # ── Profile left ─────────────────────────────────────────────────────────
    # minNeighbors=2, scaleFactor=1.05 → sensitive; handles low-light webcams
    profile_left = _cascade_detect(profile_cascade, gray_eq,
                                   scale=1.05, neighbors=2, min_sz=60)

    # ── Profile right (mirror trick) ─────────────────────────────────────────
    flipped = cv2.flip(gray_eq, 1)
    profile_right_raw = _cascade_detect(profile_cascade, flipped,
                                        scale=1.05, neighbors=2, min_sz=60)
    # Map mirrored x back to original coordinate space
    profile_right = [(W - x - w, y, w, h) for (x, y, w, h) in profile_right_raw]

    # ── Tag and pick largest ─────────────────────────────────────────────────
    tagged = (
        [(box, "frontal") for box in frontal_boxes] +
        [(box, "profile") for box in profile_left]  +
        [(box, "profile") for box in profile_right]
    )

    if not tagged:
        return None, None

    # Prefer frontal when areas are close (500px² bonus keeps frontal on top)
    def sort_key(item):
        box, ftype = item
        return box[2] * box[3] + (500 if ftype == "frontal" else 0)

    return max(tagged, key=sort_key)


# ─────────────────────────────────────────────────────────────────────────────
#  OPEN-EYE DETECTION — left and right independently
# ─────────────────────────────────────────────────────────────────────────────
def detect_open_eyes(face_roi_gray, face_w, face_h):
    """
    Run left-eye and right-eye cascades independently on the upper half of
    the face ROI (eyes are in the top ~55% of the face box).

    Returns (left_open: bool, right_open: bool)
    """
    upper_h = int(face_h * 0.55)
    upper   = face_roi_gray[:upper_h, :]

    # Split face into left/right halves
    half_w    = face_w // 2
    left_roi  = upper[:, half_w:]   # right side of image = driver's left eye
    right_roi = upper[:, :half_w]   # left  side of image = driver's right eye

    left_detected  = _cascade_detect(left_eye_cascade,  left_roi,
                                     scale=1.1, neighbors=3, min_sz=18)
    right_detected = _cascade_detect(right_eye_cascade, right_roi,
                                     scale=1.1, neighbors=3, min_sz=18)

    return bool(left_detected), bool(right_detected)


# ─────────────────────────────────────────────────────────────────────────────
#  PHONE HEURISTIC
# ─────────────────────────────────────────────────────────────────────────────
def detect_phone_heuristic(roi_gray, face_area):
    edges = cv2.Canny(roi_gray, 50, 150)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area   = w * h
        aspect = h / float(w) if w > 0 else 0
        if area > face_area * PHONE_AREA_RATIO and 1.4 < aspect < 3.5:
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
#  HUD
# ─────────────────────────────────────────────────────────────────────────────
STATUS_COLORS = {
    "NO DRIVER"  : (0,   0,   200),
    "USING PHONE": (0,   0,   255),
    "DROWSY"     : (0,   60,  255),
    "DISTRACTED" : (0,   165, 255),
    "SAFE"       : (0,   210, 80),
}


def draw_hud(frame, status, timestamp_str,
             left_open, right_open, drowsy_ctr, face_type):
    h, w  = frame.shape[:2]
    color = STATUS_COLORS.get(status, (200, 200, 200))

    # ── Top bar ──────────────────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 140), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Status indicator dot
    cv2.circle(frame, (40, 52), 18, color, -1)
    cv2.circle(frame, (40, 52), 18, (255, 255, 255), 2)

    # Status text
    cv2.putText(frame, f"STATUS: {status}", (70, 64),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, color, 2, cv2.LINE_AA)

    # Info line
    le = "OPEN"   if left_open  else "CLOSED"
    re = "OPEN"   if right_open else "CLOSED"
    ft = face_type if face_type  else "none"
    info = (f"L-eye:{le}  R-eye:{re}  "
            f"Drowsy:{drowsy_ctr}/{DROWSY_FRAMES_THRESHOLD}  "
            f"Face:{ft}  {timestamp_str}")
    cv2.putText(frame, info, (15, 108),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Drowsiness fill bar (top-right) ──────────────────────────────────────
    if drowsy_ctr > 0:
        bar_w_full = 200
        bar_w      = int((min(drowsy_ctr, DROWSY_FRAMES_THRESHOLD)
                          / DROWSY_FRAMES_THRESHOLD) * bar_w_full)
        x0 = w - bar_w_full - 15
        cv2.rectangle(frame, (x0, 118), (x0 + bar_w, 133),      (0, 50, 255), -1)
        cv2.rectangle(frame, (x0, 118), (x0 + bar_w_full, 133), (120, 120, 120), 1)
        cv2.putText(frame, "Drowsiness", (x0, 114),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 255), 1)

    # ── Bottom timestamp strip ────────────────────────────────────────────────
    cv2.rectangle(frame, (0, h - 28), (w, h), (15, 15, 15), -1)
    cv2.putText(frame, f"  Driver Monitoring System  |  {timestamp_str}",
                (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (160, 160, 160), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
#  SNAPSHOT
# ─────────────────────────────────────────────────────────────────────────────
def save_snapshot(frame, status, timestamp_str):
    safe_ts  = timestamp_str.replace(":", "-").replace(" ", "_")
    filename = os.path.join(SNAPSHOT_DIR, f"{safe_ts}_{status}.jpg")
    cv2.imwrite(filename, frame)
    print(f"[SNAPSHOT] Saved → {filename}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Webcam not found.")
        return

    print("Driver Monitor started. Press 'q' to quit, 's' for snapshot.")
    print(f"Snapshots → ./{SNAPSHOT_DIR}/  (auto every {SNAPSHOT_INTERVAL}s)")

    # Drowsy counter: counts consecutive FRONTAL frames where an eye is closed.
    # Profile frames leave this counter unchanged (we can't see eyes on a side face).
    drowsy_counter   = 0
    last_snapshot_ts = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed.")
            break

        timestamp_str = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        gray          = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_eq       = cv2.equalizeHist(gray)

        # ── Detect face ──────────────────────────────────────────────────────
        face, face_type = detect_face(gray_eq)

        # Defaults (no face found)
        status     = "NO DRIVER"
        left_open  = False
        right_open = False

        if face is not None:
            fx, fy, fw, fh = face
            face_area = fw * fh

            # Draw face box: cyan for profile, blue for frontal
            box_clr = (0, 220, 220) if face_type == "profile" else (180, 180, 255)
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), box_clr, 2)
            cv2.putText(frame, face_type, (fx, fy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_clr, 1, cv2.LINE_AA)

            face_roi_gray = gray_eq[fy:fy + fh, fx:fx + fw]
            face_roi_clr  = frame[fy:fy + fh, fx:fx + fw]

            # ── Eye state (open / closed) ─────────────────────────────────────
            # Only meaningful on frontal face; skip on profile.
            if face_type == "frontal":
                left_open, right_open = detect_open_eyes(face_roi_gray, fw, fh)

                # Draw eye region indicators on the face ROI
                half_w  = fw // 2
                upper_h = int(fh * 0.55)
                l_clr = (0, 230, 80) if left_open  else (0, 0, 255)
                r_clr = (0, 230, 80) if right_open else (0, 0, 255)
                cv2.rectangle(face_roi_clr, (half_w, 0), (fw, upper_h), l_clr, 1)
                cv2.rectangle(face_roi_clr, (0, 0), (half_w, upper_h), r_clr, 1)

                # ── Drowsiness counter ────────────────────────────────────────
                # Increment if EITHER eye is not detected as open.
                # Decrement (3x faster) if both eyes are clearly open.
                if not left_open or not right_open:
                    drowsy_counter += 1
                else:
                    drowsy_counter = max(0, drowsy_counter - 3)

            # Profile frame: leave drowsy_counter unchanged.
            # We cannot see the eyes so we have no new information.

            is_drowsy = drowsy_counter >= DROWSY_FRAMES_THRESHOLD

            # ── Phone heuristic ───────────────────────────────────────────────
            chin_y  = fy + fh
            below_h = min(fh, frame.shape[0] - chin_y)
            using_phone = False
            if below_h > 20:
                below_roi   = gray[chin_y:chin_y + below_h, fx:fx + fw]
                using_phone = detect_phone_heuristic(below_roi, face_area)

            # ── Status ladder (no NORMAL anywhere) ───────────────────────────
            if using_phone:
                status = "USING PHONE"
                cv2.putText(frame, "! PHONE DETECTED !",
                            (fx, max(fy - 12, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            STATUS_COLORS["USING PHONE"], 2, cv2.LINE_AA)

            elif is_drowsy:
                status = "DROWSY"
                cv2.putText(frame, "! DROWSINESS ALERT !",
                            (fx, max(fy - 12, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            STATUS_COLORS["DROWSY"], 2, cv2.LINE_AA)

            elif face_type == "profile" or not left_open or not right_open:
                # Profile face        → driver present but not eyes-forward
                # One/both eyes shut  → not drowsy threshold yet, but not alert
                status = "DISTRACTED"

            else:
                # Frontal face + both eyes open + not drowsy + no phone
                status = "SAFE"

        else:
            # No face found at all — true absence from frame
            drowsy_counter = 0

        # ── Draw HUD ─────────────────────────────────────────────────────────
        draw_hud(frame, status, timestamp_str,
                 left_open, right_open, drowsy_counter, face_type)

        # ── Auto snapshot ─────────────────────────────────────────────────────
        now = time.time()
        if now - last_snapshot_ts >= SNAPSHOT_INTERVAL:
            save_snapshot(frame, status, timestamp_str)
            last_snapshot_ts = now

        cv2.imshow("Driver Monitoring System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            save_snapshot(frame, status, timestamp_str)

    cap.release()
    cv2.destroyAllWindows()
    print("Monitor stopped.")


if __name__ == "__main__":
    main()
