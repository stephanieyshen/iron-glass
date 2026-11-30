# Iron Glass

Autonomous soldering assistant arm. **Stage 1:** an SO-101 arm holds a
magnifying lens and keeps it centred on the soldering iron tip as it moves.

This repo is the vision side: find the iron tip and the lens-holder marker in
a fixed camera (GoPro) view, and output the pixel gap between them. The arm
controller drives that gap to zero (pitch, session 3).

Stage 1 targets: lens within ~±1 cm of the tip, tracking lag under ~300 ms,
10 minutes without a fault.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

pytest                                   # tests on synthetic images
python scripts/detect_images.py --demo   # no camera needed; annotated images in out/
python scripts/make_markers.py --mm 30   # printable lens (id 0) and iron (id 1) markers
python scripts/live.py --lens-mm 30      # live tip + lens marker + gap, q to quit
```

New to the setup? See [docs/SETUP_MAC.md](docs/SETUP_MAC.md).

## How the tip detector works

`src/iron_glass/vision/tip_detector.py`, no training needed:

1. **Metal mask.** The tip is bare metal (grey, unsaturated). A coloured
   silicone soldering mat is saturated, so a colour threshold separates them.
2. **Clean up** the mask (morphology) and find blobs.
3. **Keep elongated blobs.** An iron shaft is long and thin.
4. **Find the long axis** with PCA. Its two ends are tip candidates.
5. **The narrower end is the tip**, because the shaft tapers to a point.

Output: tip (x, y) in pixels, direction angle, a rough confidence, and a
smoothed tip across frames (`TipTracker`).

### Tuning on your real setup

Run `python scripts/live.py`. Move the sliders in the *tuning* window until the
*mask* window shows only the iron's metal as white. Press `p` to save the
settings to `config/tip_detector.json` (committed, so everyone shares them).
Press `r` to draw a region of interest around the work area.

Works best with: a coloured (blue/green) mat, even lighting, a fixed camera.

## Session 2 checklist (tip detection), mapped to scripts

| Pitch step | How |
|---|---|
| GoPro as a webcam | Install GoPro Webcam app, USB in, then `python scripts/live.py --camera 1` (try 1, 2) |
| Measure its latency | `python scripts/latency_test.py --camera 1` (point it at the flashing window) |
| Correct lens distortion | `python scripts/calibrate_camera.py --camera 1` with a printed checkerboard. live.py then undistorts automatically |
| Lens-holder marker | `python scripts/make_markers.py`, stick id 0 on the lens holder |
| Backup marker on iron | id 1 on the **handle**; in live.py press `i` once to learn the tip offset |
| Label a few hundred frames | `s` in live.py to save frames, then `scripts/auto_label.py data/raw` to pre-label, then fix in CVAT / Label Studio |
| Fine-tune a small detector | `python ml/train_pose.py --device mps` (YOLO pose, 1 keypoint = tip) |
| Stable coordinates + measured latency | `python scripts/live.py --lens-mm 30 --log` writes per-frame tip, lens, gap and frame age to `out/logs/*.csv` (also the data for the tip-vs-lens plot in the results writeup) |

## Next (session 3, needs the arm)

- `TipLensTracker.update(frame).error` is the (dx, dy) pixel gap to send to the arm.
- Jog calibration: move each joint a little, watch how the lens marker moves in pixels, fit direction and gain.
- Safety lives in the controller: range limits, minimum-height keep-out, kill switch, fuse. Stop the arm whenever `tip_source == "none"`.
- Swap the classical tip detector for the trained model once it is better on real footage.

## Layout

```
src/iron_glass/tracking.py      tip + lens marker -> pixel gap (what the arm follows)
src/iron_glass/vision/          tip detector, ArUco markers, camera (low-latency grab, undistort)
scripts/                        live tracking, latency test, camera calibration, markers, auto-labeller
ml/                      learned detector (YOLO pose) training
config/                  tuned detector settings, camera calibration
tests/                   pytest tests on synthetic images
data/                    captured frames and datasets (not committed)
```
