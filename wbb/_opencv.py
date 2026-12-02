"""
_opencv.py — the optional OpenCV import, in one place.

OpenCV (`pip install 'wbb[fast-alpha]'`) speeds up the transparency path:

* PNG decode: about twice as fast as Pillow, and it releases the GIL, so
  several screencast frames decode in parallel threads.
* Premultiplying alpha: `cvtColor(RGBA2mRGBA)` is SIMD and bit-identical to
  the numpy implementation, at a small fraction of its time.

`cv2` is None when OpenCV is not installed or WBB_LEGACY_NO_OPENCV=1.

Threading
---------
wbb already runs one frame per worker thread, several at once. OpenCV's
own thread pool on top of that adds no frames per second, and its idle
workers spin: measured, Python CPU went from 0.9 to 2.4 cores at the same
60 fps. So on import wbb sets `cv2.setNumThreads(1)`. That is a
process-wide OpenCV setting: if your code relies on OpenCV's internal
parallelism, set the `OPENCV_FOR_THREADS_NUM` environment variable
(OpenCV's own; wbb then leaves the setting alone) or call
`cv2.setNumThreads()` after importing wbb.
"""

from __future__ import annotations

import os
from types import ModuleType

from wbb import _compat

cv2: ModuleType | None
if _compat.LEGACY_NO_OPENCV:
    cv2 = None
else:
    try:
        import cv2 as _cv2
    except Exception:  # ImportError, or a broken binary wheel
        cv2 = None
    else:
        cv2 = _cv2
        if "OPENCV_FOR_THREADS_NUM" not in os.environ:
            cv2.setNumThreads(1)


def available() -> bool:
    return cv2 is not None
