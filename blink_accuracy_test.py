"""Blink detection accuracy test.

Shows "BLINK NOW" cues at random intervals and records what the detector does:
  - detected: a blink was detected during the cue window
  - missed:   no blink was detected during the cue window
  - extra:    blinks detected outside the cue windows (false triggers, plus any
              natural blinks you didn't hold back, so try not to blink between cues)

Run it with and without your calibration to compare:
    python blink_accuracy_test.py                    # uses blink_calibration.json if present
    python blink_accuracy_test.py --no-calibration   # uses the default thresholds
Results are printed and saved to results/ as JSON.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import argparse
import json
import random
import statistics
import time
from datetime import datetime

import cv2
import mediapipe as mp

from blink_detection import BlinkDetector, average_ear, to_mediapipe_rgb, FACE_MESH_REFINE, PROCESS_WIDTH

CUE_SECONDS = 1.5      # how long "BLINK NOW" is shown
GRACE_SECONDS = 0.5    # extra time after the cue that still counts (reaction time)
WAIT_RANGE = (2.0, 4.0)  # random pause between cues, so cues can't be predicted
WINDOW = "Blink Accuracy Test"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def draw_text(frame, text, color, scale=1.6, y=None):
    h, w = frame.shape[:2]
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)[0]
    pos = ((w - size[0]) // 2, y if y is not None else h // 2)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3, cv2.LINE_AA)


def run_test(trials, use_calibration):
    detector, source = BlinkDetector.from_calibration(use_calibration)
    print(f"Thresholds from {source}: thresh={detector.thresh:.3f}, release={detector.release:.3f}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return None
    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=FACE_MESH_REFINE,
                                                min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    detected = missed = extra = 0
    reaction_times = []
    frames = frames_without_face = 0
    open_eyes_seconds = 0.0
    trial = 0
    phase = "ready"
    phase_start = phase_end = 0.0
    hit = False
    aborted = False

    try:
        while trial < trials:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            now = time.time()

            blink = False
            res = face_mesh.process(to_mediapipe_rgb(frame))  # same preprocessing as the game
            if res.multi_face_landmarks:
                blink = detector.update(average_ear(res.multi_face_landmarks[0].landmark))
            elif phase != "ready":
                frames_without_face += 1
            if phase != "ready":
                frames += 1

            if phase == "ready":
                draw_text(frame, "Look at the camera. Press SPACE to start", (255, 255, 255), 1.0)
            elif phase == "wait":
                if blink:
                    extra += 1
                if now >= phase_end:
                    open_eyes_seconds += now - phase_start
                    phase, phase_start, phase_end, hit = "cue", now, now + CUE_SECONDS + GRACE_SECONDS, False
                draw_text(frame, "Keep your eyes open", (200, 200, 200), 1.2)
            elif phase == "cue":
                if blink:
                    if hit:
                        extra += 1  # a second detection for the same cue
                    else:
                        hit = True
                        reaction_times.append(now - phase_start)
                if now >= phase_end:
                    detected += hit
                    missed += not hit
                    trial += 1
                    phase, phase_start = "wait", now
                    phase_end = now + random.uniform(*WAIT_RANGE)
                if now - phase_start < CUE_SECONDS and phase == "cue":
                    draw_text(frame, "BLINK NOW", (0, 255, 0), 2.5)

            draw_text(frame, f"Trial {trial}/{trials}   detected {detected}  missed {missed}  extra {extra}",
                      (0, 255, 255), 0.8, y=40)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                aborted = True
                break
            if phase == "ready" and key == ord(' '):
                phase, phase_start = "wait", time.time()
                phase_end = phase_start + random.uniform(*WAIT_RANGE)
    finally:
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()

    if trial == 0:
        print("No trials completed.")
        return None

    results = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "thresholds": source,
        "process_width": PROCESS_WIDTH,
        "face_mesh_refine": FACE_MESH_REFINE,
        "ear_thresh": detector.thresh,
        "ear_release": detector.release,
        "trials": trial,
        "aborted_early": aborted,
        "detected": detected,
        "missed": missed,
        "detection_rate_percent": round(100 * detected / trial, 1),
        "extra_detections": extra,
        "extra_per_minute_eyes_open": round(extra / (open_eyes_seconds / 60), 2) if open_eyes_seconds else None,
        "median_cue_to_detection_ms": round(1000 * statistics.median(reaction_times)) if reaction_times else None,
        "frames_without_face_percent": round(100 * frames_without_face / frames, 1) if frames else None,
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Measure blink detection accuracy.")
    parser.add_argument("--trials", type=int, default=50, help="number of BLINK NOW cues (default 50)")
    parser.add_argument("--no-calibration", action="store_true",
                        help="use the default thresholds instead of blink_calibration.json")
    args = parser.parse_args()

    results = run_test(args.trials, use_calibration=not args.no_calibration)
    if results is None:
        return

    print("\n=== Blink accuracy results ===")
    print(f"Thresholds:     {results['thresholds']}")
    print(f"Detected:       {results['detected']}/{results['trials']} ({results['detection_rate_percent']}%)")
    print(f"Missed:         {results['missed']}")
    print(f"Extra:          {results['extra_detections']} "
          f"({results['extra_per_minute_eyes_open']} per minute with eyes open)")
    print(f"Cue to detection (includes your reaction time): {results['median_cue_to_detection_ms']} ms median")
    print(f"Frames without a face: {results['frames_without_face_percent']}%")
    if results["aborted_early"]:
        print("(Stopped early, so these numbers cover only the completed trials.)")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    name = f"blink_accuracy_{datetime.now():%Y%m%d_%H%M%S}_{'default' if args.no_calibration else 'calibrated'}.json"
    with open(os.path.join(RESULTS_DIR, name), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to results/{name}")


if __name__ == "__main__":
    main()
