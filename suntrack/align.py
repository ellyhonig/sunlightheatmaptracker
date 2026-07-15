"""Camera-drift correction.

A backyard camera inevitably gets nudged over days (wind, bumps). Even a few pixels of
shift smears the per-pixel sun history and misaligns days when averaging. We model the
drift as pure translation (the dominant failure mode for a fixed mount) and estimate it
with phase correlation, which is robust to the big brightness changes between sun and
shade because it works on normalized frequency content, not raw pixels.
"""

from __future__ import annotations

import cv2
import numpy as np


def _prep(img: np.ndarray) -> np.ndarray:
    """BGR/RGB uint8 -> windowed float32 grayscale for phase correlation."""
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = gray.astype(np.float32)
    # Hanning window suppresses edge wrap-around artifacts in the FFT.
    win = cv2.createHanningWindow((gray.shape[1], gray.shape[0]), cv2.CV_32F)
    return gray * win


def estimate_shift(ref: np.ndarray, img: np.ndarray) -> tuple[float, float]:
    """Return (dx, dy): translate `img` by this to line it up with `ref`."""
    if ref.shape[:2] != img.shape[:2]:
        img = cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    (sx, sy), _resp = cv2.phaseCorrelate(_prep(ref), _prep(img))
    # phaseCorrelate gives the shift of `img` relative to `ref`; negate to bring it back.
    return -sx, -sy


def apply_shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate an image by (dx, dy), replicating the border to avoid black edges."""
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return img
    h, w = img.shape[:2]
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    flags = cv2.INTER_LINEAR if img.dtype != bool else cv2.INTER_NEAREST
    src = img.astype(np.uint8) if img.dtype == bool else img
    out = cv2.warpAffine(src, M, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    return out.astype(bool) if img.dtype == bool else out


def align_to(ref: np.ndarray, img: np.ndarray, max_shift: float = 40.0,
             dead_zone: float = 0.5):
    """Align `img` to `ref`. Returns (aligned_img, (dx, dy)).

    * Shifts below `dead_zone` px are ignored — sub-pixel jitter isn't worth the
      interpolation blur it would cost.
    * Shifts beyond `max_shift` px are treated as a bad estimate (camera moved a lot, or
      a garbage frame) and skipped rather than warping wildly.
    """
    dx, dy = estimate_shift(ref, img)
    if abs(dx) > max_shift or abs(dy) > max_shift:
        return img, (0.0, 0.0)
    if abs(dx) < dead_zone and abs(dy) < dead_zone:
        return img, (0.0, 0.0)
    return apply_shift(img, dx, dy), (dx, dy)
