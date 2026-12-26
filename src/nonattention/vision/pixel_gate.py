"""Not-Attention pre-gate: a cheap 64x64 grayscale pixel-diff check that decides
whether a frame is worth waking the (expensive) vision model for.

Decision order per frame:
  1. first frame                          -> (True,  "init")
  2. mean(|curr - prev|) >= threshold     -> (True,  "motion(0.0312)")
  3. now - last_wake >= heartbeat_sec     -> (True,  "heartbeat")
  4. otherwise                            -> (False, "pass(0.0021)")

The previous frame is updated on every call (so slow drift is not accumulated);
the heartbeat timer is measured from the last wake of any kind.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Optional, Tuple, Union

import numpy as np
from PIL import Image

GATE_SIZE = 64

FrameLike = Union[Image.Image, str, "os.PathLike[str]", np.ndarray]


def to_gate_array(frame: FrameLike, size: int = GATE_SIZE) -> np.ndarray:
    """Convert a frame (PIL image, path or numpy array) to a size x size
    grayscale float32 array in [0, 1]."""
    if isinstance(frame, np.ndarray):
        arr = frame
        # Fast path: already a size x size grayscale array.
        if arr.ndim == 2 and arr.shape == (size, size):
            if arr.dtype == np.float32:
                return arr.copy()
            if np.issubdtype(arr.dtype, np.floating):
                return arr.astype(np.float32)
            return arr.astype(np.float32) / 255.0
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0, 255)
        img = Image.fromarray(arr.astype(np.uint8))
    elif isinstance(frame, Image.Image):
        img = frame
    elif isinstance(frame, (str, os.PathLike)):
        with Image.open(frame) as opened:
            # Let the JPEG decoder downscale during decode (much faster).
            opened.draft("L", (size * 2, size * 2))
            if opened.mode != "L":
                opened = opened.convert("L")
            if opened.size != (size, size):
                opened = opened.resize((size, size), Image.BILINEAR)
            return np.asarray(opened, dtype=np.float32) / 255.0
    else:
        raise TypeError(f"Unsupported frame type: {type(frame)!r}")

    if img.mode != "L":
        img = img.convert("L")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


class PixelDiffGate:
    """Inhibitory-first gate: suppresses vision calls for static frames."""

    def __init__(
        self,
        diff_threshold: float = 0.02,
        heartbeat_sec: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.diff_threshold = float(diff_threshold)
        self.heartbeat_sec = float(heartbeat_sec)
        self.clock = clock
        self._prev: Optional[np.ndarray] = None
        self._last_wake: Optional[float] = None
        self.last_delta: float = 0.0

    def reset(self) -> None:
        self._prev = None
        self._last_wake = None
        self.last_delta = 0.0

    def check(self, frame: FrameLike, now: Optional[float] = None) -> Tuple[bool, str]:
        if now is None:
            now = self.clock()
        curr = to_gate_array(frame)
        prev = self._prev
        self._prev = curr

        if prev is None:
            self._last_wake = now
            self.last_delta = 0.0
            return True, "init"

        delta = float(np.mean(np.abs(curr - prev)))
        self.last_delta = delta

        if delta >= self.diff_threshold:
            self._last_wake = now
            return True, f"motion({delta:.4f})"

        if self._last_wake is None or (now - self._last_wake) >= self.heartbeat_sec:
            self._last_wake = now
            return True, "heartbeat"

        return False, f"pass({delta:.4f})"
