"""Aggregate day analyses and render heat-map overlays."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np

from .align import apply_shift, estimate_shift
from .config import Config


def load_day(cfg: Config, day: str) -> dict | None:
    path = cfg.analysis_dir / f"{day}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _match(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if arr.shape[:2] == shape:
        return arr
    interp = cv2.INTER_AREA if arr.dtype != bool else cv2.INTER_NEAREST
    resized = cv2.resize(arr.astype(np.float32), (shape[1], shape[0]), interpolation=interp)
    return resized


def aggregate(cfg: Config, days: list[str], mode: str = "average") -> dict | None:
    """Combine multiple days.

    mode:
      average -> confidence-weighted mean sun_fraction (recommended)
      min     -> worst-case sun (shadiest across days)
      max     -> best-case sun (sunniest across days)
    A pixel occluded on some days is still estimated from the days it was visible.
    """
    loaded = [d for d in (load_day(cfg, day) for day in days) if d is not None]
    if not loaded:
        return None
    def _outside(d, shp):
        if "outside_roi" in d:
            return _match(d["outside_roi"].astype(np.float32), shp) > 0.5
        return np.zeros(shp, dtype=bool)

    def _span(d):
        return float(d["span_hours"]) if "span_hours" in d else 0.0

    mean_span = float(np.mean([_span(d) for d in loaded]))

    if len(loaded) == 1:
        d = loaded[0]
        return {
            "sun_fraction": d["sun_fraction"].astype(np.float32),
            "confidence": d["confidence"].astype(np.float32),
            "occluded": d["occluded"].astype(bool),
            "outside_roi": d["outside_roi"].astype(bool) if "outside_roi" in d
                           else np.zeros_like(d["occluded"], dtype=bool),
            "reference": d["reference"],
            "span_hours": mean_span,
            "n_days": 1,
        }

    shape = loaded[0]["sun_fraction"].shape[:2]
    anchor = loaded[0]["reference"]  # first day is the alignment reference
    reference = anchor

    fracs, confs = [], []
    for i, d in enumerate(loaded):
        frac = _match(d["sun_fraction"].astype(np.float32), shape)
        conf = _match(d["confidence"].astype(np.float32), shape)
        if i > 0:
            # Correct cross-day camera drift: line this day's reference up with day 0's,
            # then shift its maps by the same amount so pixels correspond across days.
            ref_i = _match(d["reference"], shape).astype(np.uint8)
            dx, dy = estimate_shift(anchor, ref_i)
            if abs(dx) <= 40 and abs(dy) <= 40:
                frac = apply_shift(frac, dx, dy)
                conf = apply_shift(conf, dx, dy)
        fracs.append(frac)
        confs.append(conf)
    fracs = np.stack(fracs)   # (D,H,W)
    confs = np.stack(confs)    # (D,H,W)

    weight_sum = confs.sum(axis=0)
    visible = weight_sum > 1e-6

    if mode == "average":
        weighted = (fracs * confs).sum(axis=0)
        sun = np.divide(weighted, weight_sum, out=np.zeros_like(weighted), where=visible)
    else:
        masked = np.where(confs > 1e-6, fracs, np.nan)
        with np.errstate(all="ignore"):
            sun = (np.nanmin(masked, axis=0) if mode == "min" else np.nanmax(masked, axis=0))
        sun = np.nan_to_num(sun, nan=0.0)

    # Aggregate confidence = how much visible evidence backs each pixel.
    confidence = np.clip(weight_sum / len(loaded), 0.0, 1.0).astype(np.float32)
    # "Outside the include region" is geometric (same every day); don't hatch it.
    outside_roi = _outside(loaded[0], shape)
    occluded = (~visible) & (~outside_roi)

    return {
        "sun_fraction": sun.astype(np.float32),
        "confidence": confidence,
        "occluded": occluded,
        "outside_roi": outside_roi,
        "reference": reference,
        "span_hours": mean_span,
        "n_days": len(loaded),
    }


# ------------------------------------------------------------------ rendering

def _colormap(sun: np.ndarray) -> np.ndarray:
    """Map sun_fraction 0..1 to a blue(cold)->red/yellow(hot) BGR image."""
    v = np.clip(sun * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(v, cv2.COLORMAP_JET)  # BGR


def render_overlay(result: dict, alpha: float = 0.55, show_heat: bool = True,
                   show_shade: bool = True) -> np.ndarray:
    """Return an RGB uint8 image: reference photo, optionally with heat and shading.

    show_heat  : blend the sun heat map onto the photo (paint only inside the region).
    show_shade : darken + hatch blocked areas (tree / exclude) as "no data".
    With both off, the raw reference photo is returned unchanged.
    """
    ref_rgb = result["reference"]
    shape = result["sun_fraction"].shape[:2]
    ref_bgr = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR)
    ref_bgr = cv2.resize(ref_bgr, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)

    out = ref_bgr.copy()

    if show_heat:
        heat = _colormap(result["sun_fraction"])
        # Confidence scales how strongly the heat shows through: unsure pixels stay subtle.
        conf = result["confidence"][..., None]
        blend_a = alpha * np.clip(conf, 0.15, 1.0)
        out = (ref_bgr * (1 - blend_a) + heat * blend_a).astype(np.uint8)
        # Pixels merely outside the include region: no heat, just the plain photo.
        outside = result.get("outside_roi")
        if outside is not None:
            outside = outside.astype(bool)
            out[outside] = ref_bgr[outside]

    if show_shade:
        occ = result["occluded"].astype(bool)
        # Darken blocked areas (tree / exclude) and lay a diagonal hatch = "no data".
        out[occ] = (ref_bgr[occ] * 0.45).astype(np.uint8)
        h, w = shape
        yy, xx = np.mgrid[0:h, 0:w]
        hatch = (((xx + yy) % 12) < 2) & occ
        out[hatch] = (255, 255, 255)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def to_png_bytes(rgb: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()
