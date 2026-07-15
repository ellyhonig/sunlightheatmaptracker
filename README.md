# Backyard Sun Heat Map

Point a webcam at your backyard, capture frames all day for as many days as you like,
and build a heat map of **where the sun actually hits** — with the tree that partially
blocks the view handled intelligently rather than smeared into the result.

## How it works

**Capture** (`suntrack/capture.py`) runs as a background daemon. It only grabs frames
during daylight (computed from your latitude/longitude), one every few minutes, and
saves them under `data/frames/YYYY-MM-DD/`.

**Analysis** (`suntrack/analyze.py`) turns each day's frames into three maps:

- `sun_fraction` — for every pixel, the fraction of daylight it spent in **direct sun**.
- `confidence` — how much to trust that pixel.
- `occluded` — pixels that are tree/foreground, where the ground view is blocked.

Two ideas make it "smart":

1. **Per-pixel adaptive sun/shade.** Instead of one global brightness cutoff (which breaks
   on cloudy days or in shaded corners), each pixel is compared to *its own* daily
   dark→bright range. A pixel is "in sun" when it's brighter than the midpoint between
   its typical shade level (10th percentile) and full-sun level (95th percentile).

2. **The tree is found by color flicker, not brightness.** When the sun sweeps across a
   patch of grass, the patch keeps the *same color* and only its *brightness* changes.
   Tree leaves are different: they sway, and sky-gaps flicker through them, so the pixel's
   **chromaticity** (color direction, independent of brightness) jumps frame to frame.
   High chromaticity flicker ⇒ tree/foreground ⇒ excluded (shown hatched). Moderate
   flicker (dappled shade under the canopy) is kept but with reduced confidence.

**Aggregation** (`suntrack/maps.py`) combines multiple days with a **confidence-weighted**
average, so a spot the tree blocked on some days is still estimated from the days it was
visible. You can also view the sunniest (`max`) or shadiest (`min`) case across days.

## Setup

```bash
cd X:\suntracking
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell:  .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Edit `config.yaml`:
- `camera.source`: webcam index (try `0`, then `1`, …). Test it: `python -m suntrack.capture --once`
- `location`: your latitude / longitude / timezone (so it knows when it's daylight).
- `capture.interval_min`: how often to grab a frame (3 min is a good start).

## Run

```bash
# 1. Start capturing (leave running; it sleeps overnight). Ctrl+C to stop.
python -m suntrack.capture

# 2. Analyze captured days (or use the dashboard button).
python -m suntrack.analyze --all

# 3. Open the dashboard.
python -m suntrack.app
#    -> http://127.0.0.1:5000  : pick days, choose Average / Sunniest / Shadiest, render.
```

Tips for good results: mount the camera so it can't move (any shift misaligns days),
avoid pointing it into direct sun, and give it a few full days before trusting averages.

## Testing without a webcam

`python tools/make_synthetic.py` generates a fake day (a bright band sweeping across the
yard, plus a flickering "tree") so you can exercise analysis and the dashboard end-to-end.
