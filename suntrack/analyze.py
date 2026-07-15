"""Turn a day of frames into sun-exposure maps.

Run with:   python -m suntrack.analyze 2026-07-14
Or all unprocessed days:  python -m suntrack.analyze --all

Output per day: <data>/analysis/YYYY-MM-DD.npz containing
    sun_fraction : HxW float32 in [0,1]   fraction of daylight the pixel was in direct sun
    confidence   : HxW float32 in [0,1]   how trustworthy that pixel's value is
    occluded     : HxW bool               pixel is tree/foreground (view blocked), excluded
    reference    : HxWx3 uint8            a representative frame for overlaying the heat map
    n_frames     : int                    how many frames went into this day

Algorithm notes are in README.md; the short version:
  * Sunlit is decided per pixel against that pixel's OWN daily dark->bright range,
    so cloudy days and shaded corners self-calibrate instead of using one global cutoff.
  * The tree is found by CHROMATICITY FLICKER: sunlit ground keeps its color and only
    changes brightness, while leaves (and sky-gaps flickering through them) change color
    frame-to-frame. High flicker => occluded/foreground. Moderate flicker (dappled shade)
    => kept, but with reduced confidence.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import cv2
import numpy as np

from .align import align_to
from .config import Config, load_config
from .roi import exclude_mask, include_region, load_shapes


def _occlusion_mask(flicker: np.ndarray, percentile: float) -> tuple[np.ndarray, float]:
    """Split ground from tree/foreground by chromaticity flicker.

    Prefer a data-driven Otsu threshold (self-calibrates to whatever fraction of the
    frame is actually tree). But Otsu will always split even a unimodal, tree-free
    distribution somewhere, so we only trust it when the two groups are genuinely
    separated (high group's mean flicker >= 2x the low group's) and the masked area is
    plausible for a tree (<= 45% of frame). Otherwise fall back to a conservative
    percentile cut that masks only the flickeriest pixels.
    """
    f = flicker.ravel()
    fmax = float(f.max())
    if fmax <= 1e-6:
        return np.zeros_like(flicker, dtype=bool), 0.0

    scaled = np.clip(f / fmax * 255.0, 0, 255).astype(np.uint8)
    thr_scaled, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_cut = thr_scaled / 255.0 * fmax

    high = f >= otsu_cut
    low = ~high
    frac = float(high.mean())
    separated = (
        low.any() and high.any()
        and f[high].mean() >= 2.0 * max(f[low].mean(), 1e-6)
        and 0.005 <= frac <= 0.45
    )
    if separated:
        return flicker >= otsu_cut, float(otsu_cut)

    cut = max(float(np.percentile(flicker, percentile)), 1e-4)
    return flicker >= cut, cut


def _list_day_frames(cfg: Config, day: str) -> list[Path]:
    day_dir = cfg.frames_dir / day
    if not day_dir.exists():
        return []
    return sorted(day_dir.glob("*.jpg"))


def _frame_seconds(path: Path) -> float | None:
    """Seconds-since-midnight from a HHMMSS.jpg capture filename."""
    s = path.stem
    if len(s) < 6 or not s[:6].isdigit():
        return None
    return int(s[0:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6])


def _captured_span_hours(paths: list[Path]) -> float:
    """Hours between the first and last captured frame of the day."""
    secs = [t for t in (_frame_seconds(p) for p in paths) if t is not None]
    if len(secs) < 2:
        return 0.0
    return (max(secs) - min(secs)) / 3600.0


def _load_scaled(path: Path, max_width: int) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # BGR
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def analyze_day(cfg: Config, day: str) -> dict | None:
    """Compute maps for one day. Returns a dict of arrays, or None if no frames."""
    paths = _list_day_frames(cfg, day)
    if len(paths) < 3:
        return None

    a = cfg.analysis
    max_width = a.max_width

    # --- Pass 1: load frames (downscaled) and build a temporal-median reference. ---
    # The median image is dominated by STATIC geometry (fence, house, patio); moving sun
    # bands and shadows wash out. Aligning to it means illumination changes can't be
    # mistaken for camera motion, which a single-frame anchor is prone to.
    frames: list[np.ndarray] = []
    shape = None
    for p in paths:
        img = _load_scaled(p, max_width)
        if img is None:
            continue
        if shape is None:
            shape = img.shape[:2]
        elif img.shape[:2] != shape:
            img = cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        frames.append(img)

    if len(frames) < 3 or shape is None:
        return None

    median_bgr = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    ref_gray = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2GRAY)

    # --- Pass 2: drift-correct each frame to the median, then accumulate stats. ---
    ref_img = None
    n_shifted = 0
    bright_stack: list[np.ndarray] = []
    sum_c = None      # sum of chromaticity vectors  (H,W,3)
    sumsq_c = None    # sum of squares                (H,W,3)
    best_bright_mean = -1.0

    n = 0
    for img in frames:
        # Dead-zone (align_to's default) ignores sub-pixel jitter not worth interpolating.
        img, (dx, dy) = align_to(ref_gray, img)
        if abs(dx) > 0.75 or abs(dy) > 0.75:
            n_shifted += 1

        bgr = img.astype(np.float32)
        b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]

        # Luminance (Rec. 601), normalized to 0..1.
        bright = (0.114 * b + 0.587 * g + 0.299 * r) / 255.0
        bright_stack.append(bright)

        # Chromaticity: color direction independent of brightness. Sunlit ground keeps
        # this stable while only `bright` moves; leaves make it jump.
        total = bgr.sum(axis=2, keepdims=True) + 1e-6
        chroma = bgr / total  # (H,W,3), each pixel sums to ~1
        if sum_c is None:
            sum_c = np.zeros_like(chroma)
            sumsq_c = np.zeros_like(chroma)
        sum_c += chroma
        sumsq_c += chroma * chroma

        # Keep the brightest average frame as the human-facing reference photo.
        m = float(bright.mean())
        if m > best_bright_mean:
            best_bright_mean = m
            ref_img = img.copy()

        n += 1

    if n < 3 or shape is None:
        return None

    stack = np.stack(bright_stack, axis=0)  # (T,H,W), brightness 0..1

    # --- Per-pixel adaptive sun/shade levels. ---
    dark = np.percentile(stack, 10, axis=0)   # typical shade level for this pixel
    brightp = np.percentile(stack, 95, axis=0)  # typical full-sun level
    separation = brightp - dark               # how bimodal this pixel is
    per_pixel_mid = dark + a.sun_level * separation

    # --- Global sun/shade level (absolute reference). ---
    # A purely per-pixel threshold can't tell "always sunny" from "always shady" -- each
    # constant pixel just splits its own noise near 50%. So we also compute one scene-wide
    # brightness split (Otsu over a subsample of all pixels x frames) and fall back to it
    # for pixels that don't transition on their own.
    samp = stack[:, ::4, ::4].reshape(-1)
    g8 = np.clip(samp * 255.0, 0, 255).astype(np.uint8)
    gthr8, _ = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    global_thr = gthr8 / 255.0
    lo, hi = samp[samp <= global_thr], samp[samp > global_thr]
    global_shade = float(lo.mean()) if lo.size else global_thr
    global_sun = float(hi.mean()) if hi.size else global_thr
    gap = max(global_sun - global_shade, 1e-3)

    # How much a pixel transitions on its own (0 = constant, 1 = strongly bimodal).
    sep_conf = np.clip((separation - a.min_separation) / (0.5 - a.min_separation), 0.0, 1.0)
    # Blend: trust the pixel's own midpoint where it clearly transitions; fall back to the
    # absolute scene level where it's ~constant so its true brightness decides sun vs shade.
    threshold = sep_conf * per_pixel_mid + (1.0 - sep_conf) * global_thr
    sunlit = stack > threshold[None, :, :]    # (T,H,W) bool
    sun_fraction = sunlit.mean(axis=0).astype(np.float32)

    # --- Chromaticity flicker => tree / foreground. ---
    mean_c = sum_c / n
    var_c = np.maximum(sumsq_c / n - mean_c * mean_c, 0.0)
    flicker = np.sqrt(var_c.sum(axis=2)).astype(np.float32)  # (H,W)

    occluded, flick_cut = _occlusion_mask(flicker, a.occlusion_percentile)

    # --- Apply the user's drawn capture region. ---
    # `occluded` so far = the auto-detected tree. Fold the user's shapes in with these rules:
    #   * Hatch ("no data") only INSIDE the selected region: excluded shapes, plus tree.
    #   * Everything OUTSIDE the include region is just "not selected" -> plain photo,
    #     no hatch, so the heat map paints only where you drew (and the tree outside your
    #     area isn't shaded out either).
    h, w = shape
    shapes = load_shapes(cfg)
    region = include_region(shapes, h, w)     # your selected area (whole frame if none)
    excluded = exclude_mask(shapes, h, w)     # explicit blank-out shapes
    auto_tree = occluded

    hatch = excluded | (auto_tree & region)   # what to hatch as blocked
    measured = region & ~excluded & ~auto_tree
    not_measured = ~measured
    outside_roi = not_measured & ~hatch       # plain photo, no hatch
    occluded = hatch

    # --- Confidence. ---
    # Trust a pixel if EITHER it transitions cleanly on its own (sep_conf), OR it sits
    # decisively on one side of the global sun/shade level (constant, but clearly one or
    # the other). Pixels hovering near the boundary stay low-confidence.
    med_bright = np.median(stack, axis=0)
    decisive = np.clip(np.abs(med_bright - global_thr) / (0.5 * gap), 0.0, 1.0)
    # Low flicker => stable ground, not rustling canopy or dappled edges.
    flick_conf = np.clip(1.0 - flicker / (flick_cut + 1e-6), 0.0, 1.0)
    confidence = (np.maximum(sep_conf, decisive) * flick_conf).astype(np.float32)
    confidence[not_measured] = 0.0
    sun_fraction[not_measured] = 0.0

    return {
        "sun_fraction": sun_fraction,
        "confidence": confidence,
        "occluded": occluded,          # blocked (tree/exclude) -> hatched
        "outside_roi": outside_roi,    # not selected -> shown as plain photo
        "reference": cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB),
        "n_frames": np.int32(n),
        "n_drift_corrected": np.int32(n_shifted),
        "span_hours": np.float32(_captured_span_hours(paths)),
    }


def save_analysis(cfg: Config, day: str, result: dict) -> Path:
    cfg.analysis_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.analysis_dir / f"{day}.npz"
    np.savez_compressed(out, **result)
    return out


def available_days(cfg: Config) -> list[str]:
    if not cfg.frames_dir.exists():
        return []
    return sorted(d.name for d in cfg.frames_dir.iterdir() if d.is_dir())


def analyzed_days(cfg: Config) -> list[str]:
    if not cfg.analysis_dir.exists():
        return []
    return sorted(p.stem for p in cfg.analysis_dir.glob("*.npz"))


def needs_analysis(cfg: Config, day: str) -> bool:
    """True if `day` has never been analyzed, or has captured new frames since it was.

    Lets a still-accumulating day (like today) be re-analyzed on each run while finished
    past days are skipped.
    """
    out = cfg.analysis_dir / f"{day}.npz"
    if not out.exists():
        return True
    current = len(_list_day_frames(cfg, day))
    try:
        with np.load(out, allow_pickle=False) as z:
            analyzed = int(z["n_frames"])
    except Exception:
        return True
    return current > analyzed


def _valid_day(s: str) -> str:
    dt.date.fromisoformat(s)  # raises if malformed
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze captured frames into sun maps.")
    ap.add_argument("day", nargs="?", help="Day to analyze, e.g. 2026-07-14")
    ap.add_argument("--all", action="store_true", help="Analyze every day not yet analyzed.")
    ap.add_argument("--force", action="store_true", help="Re-analyze even if output exists.")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.all:
        days = [d for d in available_days(cfg) if args.force or needs_analysis(cfg, d)]
    elif args.day:
        days = [_valid_day(args.day)]
    else:
        ap.error("give a day (YYYY-MM-DD) or --all")
        return

    if not days:
        print("Nothing to analyze.")
        return

    for day in days:
        result = analyze_day(cfg, day)
        if result is None:
            print(f"[analyze] {day}: not enough frames, skipped.")
            continue
        out = save_analysis(cfg, day, result)
        occ = float(result["occluded"].mean()) * 100
        print(f"[analyze] {day}: {int(result['n_frames'])} frames, "
              f"{int(result['n_drift_corrected'])} drift-corrected, "
              f"{occ:.0f}% masked as tree/foreground -> {out}")


if __name__ == "__main__":
    main()
