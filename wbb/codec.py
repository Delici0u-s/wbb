"""
codec.py — screencast payload -> H x W x 4 RGBA uint8.

Split out of browser.py because the decode path now has to handle two
container formats and the choice is per-bridge, not per-process.

Format is sniffed from the payload's magic bytes rather than taken from
the caller's `format=` request. That is one 8-byte comparison per frame
and it removes a class of bug where a bridge's requested format and the
decoder disagree (e.g. `Page.startScreencast` was restarted with a
different format by the pool, or a caller flipped it via raw CDP).

Alpha
-----
JPEG has no alpha channel; both decoders produce 0xFF there. PNG does,
and both PNG decoders preserve it.

Decoders, fastest available first
---------------------------------
* JPEG: libjpeg-turbo (PyTurboJPEG, `wbb[fast-jpeg]`), else Pillow.
* PNG: OpenCV (`wbb[fast-alpha]`), else Pillow. OpenCV is about twice as
  fast and releases the GIL, so frames in flight decode in parallel.

`parse_and_decode` also runs the JSON parse of the CDP message, so a
large frame's parse happens on the decode thread instead of the event
loop.
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np
from PIL import Image

from wbb._opencv import cv2

try:  # optional fast JPEG path
    from turbojpeg import TJPF_RGBA, TurboJPEG

    _turbo: TurboJPEG | None = TurboJPEG()
except Exception:  # ImportError, or libturbojpeg.so missing at runtime
    _turbo = None
    TJPF_RGBA = None

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def turbojpeg_available() -> bool:
    return _turbo is not None


def _to_rgba_array(img: Image.Image) -> np.ndarray:
    # `.convert("RGBA")` copies even when the image is already RGBA;
    # skipping that saves one full-frame allocation per frame on the
    # PNG path, which is the path that can least afford it.
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    return np.asarray(img, dtype=np.uint8)


def _png_opencv(raw: bytes) -> np.ndarray | None:
    """PNG -> RGBA via OpenCV, or None to fall back to Pillow."""
    assert cv2 is not None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint8:
        return None  # 16-bit or undecodable: Pillow handles (or reports) it
    channels = 1 if img.ndim == 2 else img.shape[2]
    code = {1: cv2.COLOR_GRAY2RGBA, 3: cv2.COLOR_BGR2RGBA, 4: cv2.COLOR_BGRA2RGBA}.get(channels)
    if code is None:
        return None
    # 4 channels: swap in place, no second full-frame allocation.
    out: np.ndarray = cv2.cvtColor(img, code, dst=img if channels == 4 else None)
    return out


def resize_rgba(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resample an RGBA frame to width x height (Lanczos). Slow; a mismatch path."""
    return np.asarray(
        Image.fromarray(rgba, mode="RGBA").resize((width, height), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )


def decode_frame(data_b64: str, width: int, height: int) -> np.ndarray:
    """Decode one base64 screencast payload to an H x W x 4 uint8 RGBA array.

    Cost: one base64 decode (O(n) over the payload, one allocation), one
    image decode, and one resize *only* on a size mismatch. No per-frame
    allocation beyond the decoder's own output array on the common path.
    """
    raw = base64.b64decode(data_b64)

    if raw[:8] == _PNG_MAGIC:
        if cv2 is not None:
            rgba_cv = _png_opencv(raw)
            if rgba_cv is not None:
                if rgba_cv.shape[:2] == (height, width):
                    return rgba_cv
                return resize_rgba(rgba_cv, width, height)
        img: Image.Image = Image.open(io.BytesIO(raw))
        if img.size != (width, height):
            img = img.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
        return _to_rgba_array(img)

    if _turbo is not None:
        rgba: np.ndarray = _turbo.decode(raw, pixel_format=TJPF_RGBA)
        if rgba.shape[:2] == (height, width):
            return rgba
        return resize_rgba(rgba, width, height)

    img = Image.open(io.BytesIO(raw))
    if img.size != (width, height):
        img = img.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    return _to_rgba_array(img)


def bgra_premultiplied_to_rgba(src: np.ndarray) -> np.ndarray:
    """BGRA with premultiplied alpha (Electron's bitmaps) -> straight RGBA.

    Returns a new array; `src` (a view into the frame ring) is only read.
    Opaque frames skip the unpremultiply, which is exact for alpha 255.
    """
    if cv2 is not None:
        out: np.ndarray = cv2.cvtColor(src, cv2.COLOR_BGRA2RGBA)
        if int(out[..., 3].min()) < 255:
            cv2.cvtColor(out, cv2.COLOR_mRGBA2RGBA, dst=out)
        return out
    out = np.ascontiguousarray(src[..., [2, 1, 0, 3]])
    alpha = out[..., 3]
    if int(alpha.min()) < 255:
        a = alpha.astype(np.uint32)[..., None]
        rgb = out[..., :3].astype(np.uint32)
        with np.errstate(divide="ignore", invalid="ignore"):
            straight = np.where(a > 0, (rgb * 255 + a // 2) // np.maximum(a, 1), 0)
        out[..., :3] = np.minimum(straight, 255).astype(np.uint8)
    return out


def parse_and_decode(
    message: str | dict[str, Any], width: int, height: int
) -> tuple[dict[str, Any], np.ndarray | None, Exception | None]:
    """Parse a `Page.screencastFrame` message and decode its image.

    `message` is the raw JSON text of the CDP event, or its already parsed
    `params`. Returns `(params, rgba, error)`: `params` is always returned
    when the JSON parsed, so the caller can still acknowledge a frame whose
    image failed to decode. A JSON error is raised, since without `params`
    there is nothing to acknowledge.
    """
    params: dict[str, Any] = json.loads(message)["params"] if isinstance(message, str) else message
    try:
        return params, decode_frame(params.get("data", ""), width, height), None
    except Exception as exc:
        return params, None, exc


#: Back-compat alias. browser.py used to own this name; anything that
#: imported `wbb.browser._jpeg_to_rgba` keeps working.
_jpeg_to_rgba = decode_frame
