"""Generate synthetic backyard frames to exercise analysis without a real webcam.

Creates a fake day: a bright sunny band sweeps left->right across a green lawn while a
patch of "tree" canopy on the left flickers in color (leaves + sky gaps). Behind the
tree, the ground view is blocked. This lets us confirm the analyzer:
  * marks the flickering tree region as occluded,
  * gives the swept lawn a sensible sun_fraction gradient,
  * keeps confidence low where there's no clear sun/shade signal.

Usage:  python tools/make_synthetic.py [YYYY-MM-DD] [--frames N]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from suntrack.config import load_config  # noqa: E402


def make_day(day: str, n_frames: int) -> Path:
    cfg = load_config()
    out_dir = cfg.frames_dir / day
    out_dir.mkdir(parents=True, exist_ok=True)

    H, W = 360, 640
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng = np.random.default_rng(42)

    # Static lawn base (green), with a dirt patch, in BGR.
    base = np.zeros((H, W, 3), np.float32)
    base[..., 1] = 120  # green
    base[..., 2] = 70   # a little red
    base[..., 0] = 60   # a little blue
    dirt = (yy > 260)
    base[dirt] = (40, 80, 110)  # brownish

    # Tree canopy region on the left third — this is what should be flagged occluded.
    tree = (xx < 190) & (yy < 230)

    for i in range(n_frames):
        t = i / max(1, n_frames - 1)
        frame = base.copy()

        # Sun band sweeps across; pixels inside the band get much brighter (same color).
        center = t * (W + 200) - 100
        band = np.exp(-((xx - center) ** 2) / (2 * 90.0 ** 2))  # 0..1 gaussian stripe
        frame *= (1.0 + 1.6 * band[..., None])

        # Tree: green canopy whose COLOR flickers frame-to-frame (leaves + sky gaps).
        leaf = rng.normal(0, 22, size=(H, W, 3)).astype(np.float32)
        sky_gap = (rng.random((H, W)) < 0.06)[..., None]  # bright blue sky peeking through
        canopy = np.zeros_like(frame)
        canopy[..., 1] = 90    # dark green
        canopy = canopy + leaf
        canopy = np.where(sky_gap, np.array([230, 200, 120], np.float32), canopy)
        frame = np.where(tree[..., None], canopy, frame)

        # Mild global noise + clip.
        frame += rng.normal(0, 4, size=frame.shape).astype(np.float32)
        frame = np.clip(frame, 0, 255).astype(np.uint8)

        # Timestamp filename spread across the day.
        secs = int(8 * 3600 + t * 9 * 3600)  # 08:00 -> 17:00
        hh, mm, ss = secs // 3600, (secs % 3600) // 60, secs % 60
        name = f"{hh:02d}{mm:02d}{ss:02d}.jpg"
        cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"Wrote {n_frames} frames to {out_dir}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("day", nargs="?", default=str(dt.date.today()))
    ap.add_argument("--frames", type=int, default=60)
    args = ap.parse_args()
    make_day(args.day, args.frames)


if __name__ == "__main__":
    main()
