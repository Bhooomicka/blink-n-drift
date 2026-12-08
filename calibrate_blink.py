"""Per-user blink calibration.

Samples your eye-aspect ratio (EAR) with eyes open and closed, picks thresholds
between the two, and saves them to blink_calibration.json. The game and the
accuracy test load that file automatically.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import statistics
import time

import cv2
import mediapipe as mp

from blink_detection import (average_ear, save_calibration, to_mediapipe_rgb,
                             CALIBRATION_FILE, FACE_MESH_REFINE)

# Gap between the blink threshold and the release threshold, as a share of the
# distance between your open and closed EAR (this is the hysteresis band).
HYSTERESIS_SHARE = 0.10
MIN_SAMPLES = 20


def sample_ear(cap, face_mesh, duration):
    """Returns one averaged EAR value per frame in which a face was found."""
    ears = []
    start = time.time()
    while time.time() - start < duration:
        ret, frame = cap.read()
        if not ret:
            continue
        res = face_mesh.process(to_mediapipe_rgb(frame))  # same preprocessing as the game
        if res.multi_face_landmarks:
            ears.append(average_ear(res.multi_face_landmarks[0].landmark))
    return ears


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return
    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=FACE_MESH_REFINE)
    try:
        input("Look at the camera with your eyes OPEN, then press Enter...")
        open_ears = sample_ear(cap, face_mesh, 5)
        input("Now close your eyes firmly and press Enter (keep them closed for 3 seconds)...")
        closed_ears = sample_ear(cap, face_mesh, 3)
    finally:
        cap.release()
        face_mesh.close()

    if len(open_ears) < MIN_SAMPLES or len(closed_ears) < MIN_SAMPLES:
        print("Not enough frames with your face in view. Check the lighting and try again.")
        return

    open_mean = statistics.mean(open_ears)
    closed_mean = statistics.mean(closed_ears)
    print(f"Open EAR:   mean {open_mean:.3f} (min {min(open_ears):.3f}, max {max(open_ears):.3f})")
    print(f"Closed EAR: mean {closed_mean:.3f} (min {min(closed_ears):.3f}, max {max(closed_ears):.3f})")

    gap = abs(closed_mean - open_mean)
    if gap < 0.01:
        print("Open and closed EAR are almost the same, so blinks can't be told apart. Try again.")
        return

    # With this game's eye landmarks, EAR usually goes UP when the eyes close.
    rises_when_closed = closed_mean > open_mean
    thresh = (open_mean + closed_mean) / 2
    band = max(gap * HYSTERESIS_SHARE, 0.005)
    # The release threshold sits on the "open" side of the blink threshold.
    release = thresh - band if rises_when_closed else thresh + band

    save_calibration(thresh, release, rises_when_closed)
    print(f"\nEAR goes {'UP' if rises_when_closed else 'DOWN'} when your eyes close.")
    print(f"Saved thresh={thresh:.3f}, release={release:.3f} to {os.path.basename(CALIBRATION_FILE)}")


if __name__ == "__main__":
    main()
