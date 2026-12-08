import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)
import cv2
import mediapipe as mp
import time
import math
import statistics
from game_logic1 import Game
from blink_detection import BlinkDetector, average_ear, to_mediapipe_rgb, FACE_MESH_REFINE
# ── Config ────────────────────────────────────────────────────────
# Blink thresholds come from blink_calibration.json (run calibrate_blink.py),
# or the defaults in blink_detection.py if you haven't calibrated.
PRINT_EAR     = False       # True prints the live EAR value (useful when tuning)
HANDS_EVERY_N_FRAMES = 2    # run hand tracking every Nth frame (2 = ~15 updates/s at 30 FPS)
LANE_COUNT    = 3
SWITCH_DELAY  = 0.2
PINCH_THRESH  = 0.05
PINCH_RELEASE = 0.10
def setup_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap
def init_mediapipe():
    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    fmesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=FACE_MESH_REFINE,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return hands, fmesh

class FpsCounter:
    """Tracks frames per second and per-frame processing time (excluding the camera wait)."""

    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self.work_ms = 0.0
        self.frame_times = []   # seconds between frames
        self.work_times = []    # seconds of processing per frame
        self._last_end = None
        self._work_start = None

    def start_work(self):
        """Call right after the camera frame arrives."""
        self._work_start = time.perf_counter()

    def end_frame(self):
        now = time.perf_counter()
        if self._work_start is not None:
            work = now - self._work_start
            self.work_times.append(work)
            self.work_ms = self._smooth(self.work_ms, work * 1000)
        if self._last_end is not None:
            dt = now - self._last_end
            if 0 < dt < 1.0:  # skip pauses such as the countdown
                self.frame_times.append(dt)
                self.fps = self._smooth(self.fps, 1.0 / dt)
        self._last_end = now

    def _smooth(self, old, new):
        return new if old == 0 else self.smoothing * old + (1 - self.smoothing) * new

    def draw(self, frame):
        h, w = frame.shape[:2]
        cv2.putText(frame, f"FPS {self.fps:.0f} | {self.work_ms:.0f} ms/frame", (w - 330, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    def summary(self):
        if len(self.frame_times) < 10 or len(self.work_times) < 10:
            return "Not enough frames for an FPS summary."
        work_ms = sorted(t * 1000 for t in self.work_times)
        p95 = work_ms[int(len(work_ms) * 0.95) - 1]
        return (f"Session: {len(self.frame_times)} frames | median {1 / statistics.median(self.frame_times):.1f} FPS | "
                f"processing median {statistics.median(work_ms):.1f} ms, p95 {p95:.1f} ms per frame")


FPS = FpsCounter()

def show_frame(frame):
    """Draws the FPS overlay and shows the frame."""
    FPS.draw(frame)
    cv2.imshow("Camera", frame)

def process_blinks(rgb, fmesh, detector):
    """Returns True on the frame a blink is detected."""
    res = fmesh.process(rgb)
    if not res.multi_face_landmarks:
        return False
    ear = average_ear(res.multi_face_landmarks[0].landmark)
    blink_event = detector.update(ear)
    if PRINT_EAR:
        print(f"EAR: {ear:.3f} | State: {detector.state} | Counter: {detector.count}", end='\r')
    if blink_event:
        print(f"\nBLINK DETECTED! EAR: {ear:.3f}")
    return blink_event

def detect_pinch_and_lane(rgb, hands, pstate, lane, last_sw):
    pevt = False
    res = hands.process(rgb)
    if res.multi_hand_landmarks:
        hlm = res.multi_hand_landmarks[0]
        d = math.hypot(hlm.landmark[4].x - hlm.landmark[8].x,
                       hlm.landmark[4].y - hlm.landmark[8].y)
        if pstate == "OPEN" and d < PINCH_THRESH:
            pstate, pevt = "CLOSED", True
        elif pstate == "CLOSED" and d > PINCH_RELEASE:
            pstate = "OPEN"
        new_lane = max(0, min(LANE_COUNT - 1,
                              int(hlm.landmark[8].x * LANE_COUNT)))
        now = time.time()
        if new_lane != lane and now - last_sw > SWITCH_DELAY:
            lane, last_sw = new_lane, now
    return pstate, pevt, lane, last_sw

def handle_display_and_input(game):
    k = cv2.waitKey(1) & 0xFF
    if k == ord('d'):  # toggle the hitbox debug overlay
        game.debug_mode = not game.debug_mode
    return not (k in (ord('q'), 27) or
                cv2.getWindowProperty("Camera", cv2.WND_PROP_VISIBLE) < 1)

def draw_start(frame, fw, fh):
    """Draw the start screen on the frame."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, fh), (0, 0, 0), -1)
    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    lines = [
        "BLINK & DRIFT",
        " Drag palm across to switch lanes",
        " Try not to blink, or you might regret it",
        " Collect hearts to regain life",
        "Pinch thumb + index to start, pause, resume, or restart"
    ]
    y0 = int(fh * 0.2)
    for i, txt in enumerate(lines):
        cv2.putText(frame, txt,
                    (int(fw * 0.1), y0 + i * 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("Camera", frame)

def draw_countdown(frame, fw, fh):
    """
    Cleaner countdown with disappearing numbers
    """
    for count in range(3, 0, -1):
        # Clear previous number
        for _ in range(2):  # Show each number and clear it
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (fw, fh), (0, 0, 0), -1)
            alpha = 0.7
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            
            if _ == 0:  # Show number
                cv2.putText(frame, str(count), (fw // 2 - 50, fh // 2 + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 255, 255), 10)
            
            cv2.imshow("Camera", frame)
            cv2.waitKey(350)  # Show/clear for 350ms each
    
    # Show GO!
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, fh), (0, 0, 0), -1)
    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.putText(frame, "GO!", (fw // 2 - 80, fh // 2 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 8)
    cv2.imshow("Camera", frame)
    cv2.waitKey(500)

# --- Helper functions for game states ---
def handle_intro_state(frame, game, pinch_event, fw, fh):
    game.draw_intro(frame)
    show_frame(frame)
    if pinch_event:
        draw_countdown(frame, fw, fh) # Countdown
        game.reset()                  # Game state reset
        return "playing"
    return "intro"

def handle_playing_state(frame, game, pinch_event, blink_event, lane, fw, fh):
    if pinch_event:
        return "paused"
    
    if blink_event: # Handle blink effect
        game.on_blink()
        # Visual feedback for blink can be part of game.draw or added here
        cv2.putText(frame, "BLINK!", (fw // 2 - 100, fh // 2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4, cv2.LINE_AA)

    game.update(lane, fw, fh)
    if game.game_over: # Check game_over status after update
        return "gameover"
        
    game.draw(frame) # game.draw already handles lives
    show_frame(frame)
    return "playing"

def handle_paused_state(frame, pinch_event, fw, fh):
    # Draw paused overlay (can be a static image or drawn text)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, fh), (0, 0, 0), -1)
    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.putText(frame, "PAUSED", (fw // 2 - 150, fh // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, "Pinch to resume", (fw // 2 - 200, fh // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    show_frame(frame)
    if pinch_event:
        return "playing"
    return "paused"

def handle_gameover_state(frame, game, pinch_event, fw, fh):
    game.draw_game_over(frame)
    show_frame(frame)
    if pinch_event:
        draw_countdown(frame, fw, fh) # Countdown
        game.reset()                  # Game state reset
        return "playing"
    return "gameover"

# ── Main Game Loop ────────────────────────────────────────────────
def run_game_loop(cap, fw, fh, hands, fmesh):
    current_game_state = "intro" # Renamed 'state' to 'current_game_state' for clarity
    lane = LANE_COUNT // 2 # Initial lane
    last_sw = 0.0
    detector, source = BlinkDetector.from_calibration()
    print(f"Blink thresholds from {source}: thresh={detector.thresh:.3f}, release={detector.release:.3f}")
    pinch_st = "OPEN"
    frame_no = 0
    game = Game(LANE_COUNT)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break
        FPS.start_work()
        frame = cv2.flip(frame, 1)
        rgb = to_mediapipe_rgb(frame)  # small read-only copy for MediaPipe; the game draws on `frame`
        frame_no += 1
        # Blink detection (every frame: a blink only lasts a few frames)
        blink_event_flag = process_blinks(rgb, fmesh, detector)
        # Pinch detection and lane switching (hands move slower, so not every frame)
        if frame_no % HANDS_EVERY_N_FRAMES == 0:
            pinch_st, pinch_event_flag, new_lane, last_sw = detect_pinch_and_lane(
                rgb, hands, pinch_st, lane, last_sw)
            lane = new_lane # Update lane based on detection
        else:
            pinch_event_flag = False
        # --- Game State Machine ---
        if current_game_state == "intro":
            current_game_state = handle_intro_state(frame, game, pinch_event_flag, fw, fh)
        
        elif current_game_state == "playing":
            current_game_state = handle_playing_state(frame, game, pinch_event_flag, blink_event_flag, lane, fw, fh)
        
        elif current_game_state == "paused":
            current_game_state = handle_paused_state(frame, pinch_event_flag, fw, fh)
            
        elif current_game_state == "gameover":
            current_game_state = handle_gameover_state(frame, game, pinch_event_flag, fw, fh)
        FPS.end_frame()
        if not handle_display_and_input(game):
            break
    # Release resources if loop breaks
    hands.close()
    fmesh.close()

def main():
    cap = setup_camera()
    if not cap:
        return

    ret, first = cap.read()
    if not ret:
        print("ERROR: Couldn't read initial frame.")
        return
    first = cv2.flip(first, 1)
    fh, fw = first.shape[:2]

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("Camera", fw, fh)

    hands, fmesh = init_mediapipe()
    try:
        run_game_loop(cap, fw, fh, hands, fmesh)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n" + FPS.summary())

if __name__ == "__main__":
    main()
