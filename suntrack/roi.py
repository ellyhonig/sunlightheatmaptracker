"""User-drawn capture region (region of interest).

The auto-detection masks the tree by flicker, but the user also wants to say explicitly
"only measure inside these shapes" and/or "never measure inside those". Shapes are drawn
freehand as closed polygons and stored in NORMALIZED coordinates (each point is a
fraction of width/height) so they survive resolution changes, and persisted to
data/roi.json so edits stick across restarts.

A shape: {"type": "include"|"exclude", "points": [[x, y], [x, y], ...]}
    points : polygon vertices, each as [fraction-of-width, fraction-of-height]
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import Config


def roi_path(cfg: Config) -> Path:
    return cfg.data_dir / "roi.json"


def load_shapes(cfg: Config) -> list[dict]:
    p = roi_path(cfg)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
        return list(data.get("shapes", []))
    except Exception:
        return []


def _clean_points(pts) -> list[list[float]]:
    out = []
    for pt in pts:
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        out.append([min(1.0, max(0.0, x)), min(1.0, max(0.0, y))])
    return out


def save_shapes(cfg: Config, shapes: list[dict]) -> Path:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    p = roi_path(cfg)
    clean = []
    for s in shapes:
        pts = _clean_points(s.get("points", []))
        if len(pts) < 3:  # need a real polygon
            continue
        clean.append({
            "type": "exclude" if s.get("type") == "exclude" else "include",
            "points": pts,
        })
    p.write_text(json.dumps({"shapes": clean}, indent=2))
    return p


def _fill(shape: dict, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([[round(x * w), round(y * h)] for x, y in shape["points"]], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def exclude_mask(shapes: list[dict], h: int, w: int) -> np.ndarray:
    """Union of all EXCLUDE shapes (pixels the user explicitly blanked out)."""
    out = np.zeros((h, w), dtype=bool)
    for s in shapes:
        if s.get("type") == "exclude" and len(s.get("points", [])) >= 3:
            out |= _fill(s, h, w)
    return out


def has_includes(shapes: list[dict]) -> bool:
    return any(s.get("type") != "exclude" and len(s.get("points", [])) >= 3 for s in shapes)


def include_region(shapes: list[dict], h: int, w: int) -> np.ndarray:
    """Union of INCLUDE shapes, or the whole frame if the user drew no includes."""
    if not has_includes(shapes):
        return np.ones((h, w), dtype=bool)
    out = np.zeros((h, w), dtype=bool)
    for s in shapes:
        if s.get("type") != "exclude" and len(s.get("points", [])) >= 3:
            out |= _fill(s, h, w)
    return out


def allowed_mask(shapes: list[dict], h: int, w: int) -> np.ndarray:
    """Return a boolean HxW mask of pixels the user permits for analysis.

    Rules:
      * If any INCLUDE shapes exist, start from their union (only those areas count);
        otherwise start from the whole frame.
      * Then subtract every EXCLUDE shape.
    With no shapes at all, everything is allowed (unchanged behavior).
    """
    shapes = [s for s in shapes if len(s.get("points", [])) >= 3]
    if not shapes:
        return np.ones((h, w), dtype=bool)

    includes = [s for s in shapes if s.get("type") != "exclude"]
    excludes = [s for s in shapes if s.get("type") == "exclude"]

    if includes:
        allowed = np.zeros((h, w), dtype=bool)
        for s in includes:
            allowed |= _fill(s, h, w)
    else:
        allowed = np.ones((h, w), dtype=bool)

    for s in excludes:
        allowed &= ~_fill(s, h, w)

    return allowed
