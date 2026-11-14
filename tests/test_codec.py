from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from helpers import random_rgba
from PIL import Image

from wbb.codec import decode_frame


def _encode(arr: np.ndarray, fmt: str) -> str:
    img = Image.fromarray(arr, "RGBA")
    if fmt == "JPEG":
        img = img.convert("RGB")
    out = io.BytesIO()
    img.save(out, format=fmt, quality=100) if fmt == "JPEG" else img.save(out, format=fmt)
    return base64.b64encode(out.getvalue()).decode()


@pytest.mark.parametrize("w,h", [(1, 1), (33, 17)])
def test_png_is_lossless(rng, w, h) -> None:
    arr = random_rgba(rng, w, h)
    np.testing.assert_array_equal(decode_frame(_encode(arr, "PNG"), w, h), arr)


def test_jpeg_decodes_to_opaque_rgba() -> None:
    arr = np.zeros((16, 24, 4), np.uint8)
    arr[..., 0], arr[..., 3] = 200, 255
    out = decode_frame(_encode(arr, "JPEG"), 24, 16)
    assert out.shape == (16, 24, 4) and out.dtype == np.uint8
    assert (out[..., 3] == 255).all()
    assert abs(int(out[..., 0].mean()) - 200) <= 3


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_size_mismatch_is_resized_to_requested(rng, fmt) -> None:
    arr = random_rgba(rng, 40, 30)
    assert decode_frame(_encode(arr, fmt), 7, 50).shape == (50, 7, 4)
