"""Blink detection from MediaPipe Face Mesh eye landmarks.

Shared by the game (main.py), the calibration script (calibrate_blink.py)
and the accuracy test (blink_accuracy_test.py), so all three use the same detector.

Note on direction: with the eye landmarks used here, the eye-aspect ratio (EAR)
goes UP when the eyes close (the textbook EAR goes down). Calibration records
which way it moves for each user, and the detector handles both.
"""
import json
import math
import os

LEFT_EYE_IDS = [33, 246, 161, 160, 159, 158]
RIGHT_EYE_IDS = [362, 398, 382, 381, 380, 373]

# Used when there is no calibration file
DEFAULT_EAR_THRESH = 2.280
DEFAULT_EAR_RELEASE = 2.260
DEFAULT_EAR_RISES_WHEN_CLOSED = True

# The eyes must look closed for this many frames in a row to count as a blink
# (debouncing). The old value 2.4 behaved exactly like 3, because the counter is a whole number.
BLINK_FRAMES = 3

CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blink_calibration.json")

# ── Performance settings, shared by the game, calibration and accuracy test ──
# MediaPipe gets a copy of each frame scaled down to this width. Its models work
# on small inputs internally and its landmarks are fractions of the frame, so
# the game logic doesn't change; only resizing/conversion work gets cheaper.
# Set to None to process full-size frames.
PROCESS_WIDTH = 640
# Face Mesh's extra refinement model (eyes, lips, irises). It can make the eyelid
# points more precise, so check blink accuracy before turning it off.
FACE_MESH_REFINE = True


def to_mediapipe_rgb(frame):
    """Downscaled, read-only RGB copy of a BGR camera frame, ready for MediaPipe."""
    import cv2
    h, w = frame.shape[:2]
    if PROCESS_WIDTH and w > PROCESS_WIDTH:
        frame = cv2.resize(frame, (PROCESS_WIDTH, round(h * PROCESS_WIDTH / w)),
                           interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False  # lets MediaPipe use the frame without copying it
    return rgb


def compute_ear(lm, idxs):
    """Eye-aspect ratio: (two vertical distances) / (2 x horizontal distance)."""
    p = [lm[i] for i in idxs]
    v1 = math.hypot(p[1].x - p[5].x, p[1].y - p[5].y)
    v2 = math.hypot(p[2].x - p[4].x, p[2].y - p[4].y)
    h = math.hypot(p[0].x - p[3].x, p[0].y - p[3].y)
    return (v1 + v2) / (2.0 * h) if h != 0 else 0.0


def average_ear(lm):
    """Mean EAR of both eyes."""
    return (compute_ear(lm, LEFT_EYE_IDS) + compute_ear(lm, RIGHT_EYE_IDS)) / 2.0


def load_calibration(path=CALIBRATION_FILE):
    """Returns (thresh, release, rises_when_closed, source)."""
    defaults = (DEFAULT_EAR_THRESH, DEFAULT_EAR_RELEASE, DEFAULT_EAR_RISES_WHEN_CLOSED, "defaults")
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return (float(data["ear_thresh"]), float(data["ear_release"]),
                bool(data["ear_rises_when_closed"]), "calibration file")
    except FileNotFoundError:
        return defaults
    except (ValueError, KeyError, TypeError) as e:
        print(f"Warning: could not read {os.path.basename(path)} ({e}); using default thresholds.")
        return defaults


def save_calibration(thresh, release, rises_when_closed, path=CALIBRATION_FILE):
    with open(path, "w") as f:
        json.dump({"ear_thresh": round(thresh, 4),
                   "ear_release": round(release, 4),
                   "ear_rises_when_closed": rises_when_closed}, f, indent=2)


class BlinkDetector:
    """Turns one EAR value per frame into blink events.

    - Hysteresis: a blink starts when EAR crosses `thresh`, and the eyes only count
      as open again after EAR crosses back past `release`. Noise near a single
      threshold can't fire repeated blinks.
    - Debouncing: the eyes must look closed for `blink_frames` frames in a row.
    """

    def __init__(self, thresh, release, rises_when_closed=True, blink_frames=BLINK_FRAMES):
        self.thresh = thresh
        self.release = release
        self.rises_when_closed = rises_when_closed
        self.blink_frames = blink_frames
        self.state = "OPEN"
        self.count = 0

    @classmethod
    def from_calibration(cls, use_calibration=True):
        """Returns (detector, source) where source is 'calibration file' or 'defaults'."""
        if use_calibration:
            thresh, release, rises, source = load_calibration()
        else:
            thresh, release, rises, source = (DEFAULT_EAR_THRESH, DEFAULT_EAR_RELEASE,
                                              DEFAULT_EAR_RISES_WHEN_CLOSED, "defaults")
        return cls(thresh, release, rises), source

    def update(self, ear):
        """Feed one EAR value. Returns True on the frame a blink is detected."""
        if self.rises_when_closed:
            looks_closed, looks_open = ear > self.thresh, ear < self.release
        else:
            looks_closed, looks_open = ear < self.thresh, ear > self.release

        if self.state == "OPEN":
            if looks_closed:
                self.count += 1
                if self.count >= self.blink_frames:
                    self.state = "CLOSED"
                    self.count = 0
                    return True
            else:
                self.count = 0
        elif looks_open:
            self.state = "OPEN"
            self.count = 0
        return False
