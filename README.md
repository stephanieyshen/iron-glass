# Iron Glass

A robot arm that helps you solder. For now (stage 1) it just holds a magnifying
glass and keeps it right over the tip of your soldering iron while you work.
The arm is an SO101.

This repo is the vision part. A GoPro sits still and watches the desk. The code
finds the iron tip and a little printed marker on the lens holder, then works
out how far apart they are in the picture. Later on the arm will just keep
moving until that gap is zero.

What we're aiming for in stage 1:

* lens stays within about 1 cm of the tip
* under about 300 ms of lag
* runs 10 minutes straight without messing up

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

pytest                                   # runs the tests on fake images
python scripts/detect_images.py --demo   # no camera needed, results land in out/
python scripts/make_markers.py --mm 30   # printable markers for the lens (id 0) and iron (id 1)
python scripts/live.py --lens-mm 30      # the real thing, press q to quit
```

First time setting up a Mac? Check out [docs/SETUP_MAC.md](docs/SETUP_MAC.md).

## How it finds the tip

All the logic is in `src/iron_glass/vision/tip_detector.py`. There's no AI
model involved, just some classic image tricks:

1. **Look for metal.** The tip is bare grey metal. A colourful silicone mat is
   really saturated, so it's easy to tell the two apart by colour.
2. **Clean it up** and grab the blobs that are left.
3. **Keep the long skinny ones.** That's what an iron looks like.
4. **Find which way the blob points.** Its two ends are where the tip could be.
5. **Pick the narrower end.** Irons taper to a point, so that's the tip.

You get back the tip position in pixels, which way it's pointing, a rough
confidence score, and a smoothed version that doesn't jitter between frames
(that's `TipTracker`).

### Tuning it for your desk

Run `python scripts/live.py`. Drag the sliders in the *tuning* window until
only the iron's metal shows up white in the *mask* window. Hit `p` to save
your settings to `config/tip_detector.json`. That file is in git, so everyone
gets the same settings. Hit `r` if you want to draw a box around just the
work area.

It works best with a blue or green mat, even lighting, and a camera that
doesn't move.

## Session 2 checklist

Here's each step from the pitch and how to do it.

**Use the GoPro as a webcam.** Install the GoPro Webcam app, plug it in over
USB, then run `python scripts/live.py --camera 1`. If that's not it, try 2.

**Measure its lag.** Run `python scripts/latency_test.py --camera 1` and point
the camera at the flashing window.

**Fix the fisheye look.** Print a checkerboard and run
`python scripts/calibrate_camera.py --camera 1`. After that, live.py corrects
it for you automatically.

**Put a marker on the lens holder.** Run `python scripts/make_markers.py` and
stick marker 0 on the lens holder.

**Add a backup marker on the iron.** Stick marker 1 on the **handle**. In
live.py, press `i` once so it learns where the tip is compared to the marker.

**Label a few hundred frames.** Press `s` in live.py to save frames. Then run
`python scripts/auto_label.py data/raw` to get a first pass of labels, and fix
them up in CVAT or Label Studio.

**Train a small detector.** Run `python ml/train_pose.py --device mps`. It's a
YOLO pose model that finds one point, the tip.

**Get steady coordinates and real lag numbers.** Run
`python scripts/live.py --lens-mm 30 --log`. Every frame's tip, lens, gap and
frame age get saved to `out/logs/`. That's also the data for the tip vs lens
plot in the writeup.

## Coming up in session 3 (once we have the arm)

* `TipLensTracker.update(frame).error` gives you the gap in pixels. That's
  what goes to the arm.
* Figure out how the arm moves: nudge each joint a bit, watch where the lens
  marker goes on screen, and work out the direction and how far it moves.
* The arm controller handles safety: range limits, a minimum height so it
  never dips too low, a kill switch, and a fuse. If `tip_source == "none"`,
  the arm stops.
* Once the trained model beats the classic detector on real footage, swap it in.

## What's where

```
src/iron_glass/tracking.py   tip + lens marker = the gap the arm follows
src/iron_glass/vision/       tip detector, markers, camera stuff (fast frame grab, fisheye fix)
scripts/                     live tracking, lag test, camera calibration, markers, auto labeller
ml/                          training for the learned detector (YOLO pose)
config/                      saved detector settings and camera calibration
tests/                       pytest tests on fake images
data/                        saved frames and datasets (not in git)
```
