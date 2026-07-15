"""Background capture daemon: grab one webcam frame every N minutes during daylight.

Run with:  python -m suntrack.capture
Stop with Ctrl+C. Safe to leave running for days; it sleeps through the night.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

import cv2

from .config import Config, load_config
from .solar import daylight_window, now_local

# On Windows the default MSMF backend often fails to grab frames (error 0xC00D3704).
# DirectShow (CAP_DSHOW) is far more reliable there, so we try it first.
_BACKENDS = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("ANY", cv2.CAP_ANY),
]


def _open_camera(cfg: Config):
    """Open the camera, trying reliable backends in order. Returns an opened capture."""
    source = cfg.camera.source
    last_err = None
    # A URL/string source (IP camera) shouldn't get a device backend hint.
    backends = _BACKENDS if isinstance(source, int) else [("ANY", cv2.CAP_ANY)]
    for name, backend in backends:
        cap = cv2.VideoCapture(source, backend)
        if cap.isOpened():
            # Confirm it can actually produce a frame with this backend.
            for _ in range(max(1, cfg.camera.warmup_frames)):
                ok, _frame = cap.read()
                time.sleep(0.1)
            if ok:
                print(f"[capture] camera opened via {name} backend")
                return cap
            last_err = f"{name}: opened but returned no frames"
            cap.release()
        else:
            last_err = f"{name}: could not open"
    raise RuntimeError(
        f"Could not capture from camera source {source!r} ({last_err}). "
        "Try a different device index in config.yaml (0, 1, 2...), and close any other "
        "app that might be using the webcam (Zoom, Teams, browser tabs, Camera app)."
    )


def grab_frame(cfg: Config):
    """Open the camera, discard warmup frames, return one BGR frame (or None)."""
    cap = _open_camera(cfg)
    try:
        ok, frame = cap.read()
        if not ok:  # one retry
            time.sleep(0.2)
            ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def save_frame(cfg: Config, frame, when: dt.datetime) -> str:
    day_dir = cfg.frames_dir / when.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / (when.strftime("%H%M%S") + ".jpg")
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return str(path)


def run(cfg: Config) -> None:
    interval = dt.timedelta(minutes=cfg.capture.interval_min)
    print(f"[capture] starting. interval={cfg.capture.interval_min} min, "
          f"source={cfg.camera.source!r}, data={cfg.frames_dir}")
    while True:
        now = now_local(cfg.location)
        start, end = daylight_window(cfg.location, now.date())

        if now < start:
            _sleep_until(start, "before sunrise")
            continue
        if now > end:
            # Sleep until tomorrow's start.
            tomorrow = (now + dt.timedelta(days=1)).date()
            nxt, _ = daylight_window(cfg.location, tomorrow)
            _sleep_until(nxt, "after sunset")
            continue

        try:
            frame = grab_frame(cfg)
            if frame is None:
                print("[capture] WARNING: camera returned no frame; retrying next tick.")
            else:
                path = save_frame(cfg, frame, now)
                print(f"[capture] {now:%H:%M:%S} -> {path}")
        except Exception as exc:  # keep the daemon alive through transient errors
            print(f"[capture] ERROR: {exc}", file=sys.stderr)

        _sleep_seconds(interval.total_seconds())


def _sleep_seconds(seconds: float) -> None:
    time.sleep(max(1.0, seconds))


def _sleep_until(target: dt.datetime, why: str) -> None:
    seconds = (target - now_local(load_config().location)).total_seconds()
    seconds = max(30.0, seconds)
    print(f"[capture] {why}; sleeping {seconds/60:.0f} min until {target:%Y-%m-%d %H:%M}")
    # Sleep in chunks so Ctrl+C stays responsive.
    end = time.time() + seconds
    while time.time() < end:
        time.sleep(min(60.0, end - time.time()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Sun-tracking capture daemon.")
    ap.add_argument("--config", help="Path to config.yaml", default=None)
    ap.add_argument("--once", action="store_true",
                    help="Grab a single frame now (ignores daylight window) and exit. Good for testing the camera.")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.once:
        frame = grab_frame(cfg)
        if frame is None:
            print("No frame captured — check camera source.", file=sys.stderr)
            sys.exit(1)
        path = save_frame(cfg, frame, now_local(cfg.location))
        print(f"Saved test frame: {path}  ({frame.shape[1]}x{frame.shape[0]})")
        return

    try:
        run(cfg)
    except KeyboardInterrupt:
        print("\n[capture] stopped.")


if __name__ == "__main__":
    main()
