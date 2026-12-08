# Blink 'n Drift

A camera-powered lane-switching game: **you** steer with your hand, every blink ramps up the difficulty,
pinch to start/pause/restart, and collect items to manage your lives.

Team project by Raed ([@Raed2180416](https://github.com/Raed2180416)) and Bhooomicka DG
([@Bhooomicka](https://github.com/Bhooomicka)).

---

## 🚀 Features

- **Hand lane control**: move your palm left/right to switch between 3 lanes
- **Blink to increase difficulty**: each blink permanently speeds up obstacles and spawns
- **Coins**: who doesn't like some good old money
- **Hearts**: regain a life when you collect one after losing one
- **Lives**: you start with 3; crash into obstacles to lose them
- **Score & high score**: dodge obstacles to score; your best run is saved locally
- **Pinch gestures**: pinch thumb + index to **start**, **pause / resume** and **restart**
- **FPS counter**: live frames per second and processing time per frame, with a summary when you quit

## 🎮 Controls

| Action | How |
|---|---|
| Switch lanes | Move your palm left / right |
| Start, pause, resume, restart | Pinch thumb + index finger |
| Show / hide hitboxes | `d` |
| Quit | `q` or `Esc` |

---

## 🧰 Requirements

- **Python 3.9–3.12** (MediaPipe 0.10.21 doesn't install on 3.13+)
- A webcam (internal or USB)
- Windows or macOS (on macOS, allow camera access for your terminal or editor)

## ⚙️ Setup

```sh
python3.12 -m venv venv          # or any Python 3.9–3.12
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Why the version pin: MediaPipe 0.10.30 and newer removed the `mp.solutions` API (Face Mesh, Hands)
this game is built on.

## ▶️ Run

```sh
python calibrate_blink.py   # recommended once per player: tunes blink detection to your eyes
python main.py              # play
```

---

## 👁️ How blink detection works

1. **MediaPipe Face Mesh** finds 468+ face landmarks every frame.
2. Six landmarks around each eye give the **eye-aspect ratio (EAR)**: two vertical distances divided by
   twice the horizontal distance, averaged over both eyes.
3. **Hysteresis**: a blink starts when EAR crosses the blink threshold, and the eyes only count as open again
   after EAR crosses back past a separate release threshold, so noise near one threshold can't fire repeated blinks.
4. **Debouncing**: the eyes must look closed for 3 frames in a row.
5. **Per-user calibration** (`calibrate_blink.py`) samples your EAR with eyes open and closed, puts the threshold
   between them and saves it to `blink_calibration.json`, which the game loads automatically.

Note: with the eye landmarks used here, EAR goes **up** when the eyes close (the textbook EAR goes down).
Calibration detects which way it moves, so the detector works either way.

The detector lives in `blink_detection.py`, shared by the game, the calibration and the accuracy test.

## 📏 Measuring blink accuracy

```sh
python blink_accuracy_test.py                     # with your calibration
python blink_accuracy_test.py --no-calibration    # with the default thresholds
python blink_accuracy_test.py --trials 20         # shorter run
```

The test shows **BLINK NOW** at random moments and counts:

- **detected**: a blink was detected during the cue
- **missed**: no blink was detected during the cue
- **extra**: detections between cues (false triggers, plus any natural blinks, so try not to blink between cues)

Results are printed and saved as JSON in `results/`.

## 📁 Files

| File | What it does |
|---|---|
| `main.py` | Camera loop, gesture handling, game states, FPS counter |
| `game_logic1.py` | Game objects, spawning, collisions, drawing |
| `blink_detection.py` | EAR calculation, blink detector, calibration file handling |
| `calibrate_blink.py` | Per-user calibration |
| `blink_accuracy_test.py` | Blink accuracy measurement |
| `images/` | Sprites |
