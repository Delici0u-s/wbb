"""OpenCV fast paths match the Pillow/numpy reference paths exactly."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from wbb import codec
from wbb import filters_alpha as fa

cv2 = pytest.importorskip("cv2")


def _png_b64(arr: np.ndarray, mode: str) -> str:
    out = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def _decode_without_opencv(monkeypatch, data: str, w: int, h: int) -> np.ndarray:
    with monkeypatch.context() as m:
        m.setattr(codec, "cv2", None)
        return codec.decode_frame(data, w, h)


@pytest.mark.parametrize(
    "mode,shape",
    [("RGBA", (5, 7, 4)), ("RGB", (5, 7, 3)), ("L", (5, 7)), ("RGBA", (1, 1, 4)),
     ("RGBA", (64, 333, 4))],
)
def test_png_decode_matches_pillow(monkeypatch, rng, mode, shape) -> None:
    arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
    data = _png_b64(arr, mode)
    h, w = shape[:2]
    fast = codec.decode_frame(data, w, h)
    ref = _decode_without_opencv(monkeypatch, data, w, h)
    assert fast.shape == (h, w, 4) and fast.dtype == np.uint8
    np.testing.assert_array_equal(fast, ref)


def test_png_decode_resizes_to_requested_size(rng) -> None:
    data = _png_b64(rng.integers(0, 256, size=(10, 20, 4), dtype=np.uint8), "RGBA")
    assert codec.decode_frame(data, 40, 30).shape == (30, 40, 4)


def test_parse_and_decode_from_raw_message(rng) -> None:
    arr = rng.integers(0, 256, size=(3, 4, 4), dtype=np.uint8)
    msg = json.dumps({"method": "Page.screencastFrame",
                      "params": {"data": _png_b64(arr, "RGBA"), "sessionId": 7}})
    params, rgba, err = codec.parse_and_decode(msg, 4, 3)
    assert err is None and params["sessionId"] == 7
    np.testing.assert_array_equal(rgba, arr)


def test_parse_and_decode_keeps_params_on_bad_image() -> None:
    params, rgba, err = codec.parse_and_decode({"data": "bm90IGFuIGltYWdl", "sessionId": 3}, 4, 3)
    assert params["sessionId"] == 3  # still acknowledgeable
    assert rgba is None and err is not None


def _all_value_alpha_pairs() -> np.ndarray:
    v, a = np.meshgrid(np.arange(256), np.arange(256))
    arr = np.zeros((256, 256, 4), np.uint8)
    arr[..., 0] = v
    arr[..., 1] = 255 - v
    arr[..., 2] = v // 2
    arr[..., 3] = a
    return arr


def test_premultiply_opencv_matches_numpy_for_every_pair(monkeypatch) -> None:
    arr = _all_value_alpha_pairs()
    fast = arr.copy()
    fa._premultiply_inplace(fast)
    ref = arr.copy()
    with monkeypatch.context() as m:
        m.setattr(fa, "cv2", None)
        fa._premultiply_inplace(ref)
    np.testing.assert_array_equal(fast, ref)


def test_premultiply_non_contiguous_falls_back(monkeypatch) -> None:
    arr = _all_value_alpha_pairs()
    big = np.zeros((256, 512, 4), np.uint8)
    view = big[:, ::2]  # strided, writeable
    view[...] = arr
    fa._premultiply_inplace(view)
    ref = arr.copy()
    with monkeypatch.context() as m:
        m.setattr(fa, "cv2", None)
        fa._premultiply_inplace(ref)
    np.testing.assert_array_equal(view, ref)
