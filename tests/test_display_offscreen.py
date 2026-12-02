"""Texture upload paths, checked on SDL's offscreen video driver.

The offscreen driver gives a real renderer with no visible window, so
these run on any machine with PySDL2 and never touch the desktop. Each
case runs in a fresh interpreter: SDL's init state is process-global.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from wbb.buffer import FrameBuffer
from wbb.display.geometry import scaled_size

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("sdl2") is None, reason="needs PySDL2"
)

#: Prelude for every subprocess: a window plus a read-back of what the
#: renderer would draw for the current texture.
_PRELUDE = """
import ctypes, numpy as np, sdl2
from wbb.display._window import SDLWindow

def readback(win, w, h):
    sdl2.SDL_RenderClear(win.renderer)
    sdl2.SDL_RenderCopy(win.renderer, win._texture, win._src_rect, None)
    out = np.zeros((h, w, 4), np.uint8)
    rc = sdl2.SDL_RenderReadPixels(win.renderer, None, sdl2.SDL_PIXELFORMAT_ABGR8888,
                                   out.ctypes.data_as(ctypes.c_void_p), w * 4)
    assert rc == 0, sdl2.SDL_GetError()
    return out

rng = np.random.default_rng(0)
"""


def _run_offscreen(body: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        capture_output=True, text=True, timeout=60, check=False,
        env={**os.environ, "SDL_VIDEODRIVER": "offscreen"},
    )
    if "offscreen" in out.stderr and "not available" in out.stderr:
        pytest.skip("SDL offscreen video driver not available")
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_lock_path_uploads_exact_pixels_including_padded_rows() -> None:
    # The second frame is smaller than the texture, so it is written into a
    # sub-rectangle whose rows are padded to the texture pitch.
    out = _run_offscreen("""
        win = SDLWindow(64, 32, title="t", wm_class="t", borderless=True)
        for w, h in ((64, 32), (40, 20), (64, 32), (1, 1)):
            frame = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            win.push_frame(frame)
            assert win.size() == (w, h), win.size()
            got = readback(win, w, h)
            assert np.array_equal(got[..., :3], frame[..., :3]), (w, h)
        win.close()
        print("ok")
    """)
    assert out.strip() == "ok"


def test_lock_frame_view_is_filled_from_outside() -> None:
    out = _run_offscreen("""
        win = SDLWindow(64, 32, title="t", wm_class="t", borderless=True)
        win.push_frame(np.zeros((32, 64, 4), np.uint8))  # capacity 64x32
        frame = rng.integers(0, 256, (20, 40, 4), dtype=np.uint8)
        view, resized = win.lock_frame(40, 20)
        assert resized and view.shape == (20, 40, 4) and view.flags.writeable
        assert win.lock_frame(40, 20) is None  # already locked
        view[...] = frame
        del view
        win.unlock_and_present()
        got = readback(win, 40, 20)
        assert np.array_equal(got[..., :3], frame[..., :3])
        win.close()
        print("ok")
    """)
    assert out.strip() == "ok"


def test_scaled_window_is_stretched() -> None:
    out = _run_offscreen("""
        # DisplayClient creates the window at the scaled size; so does this.
        win = SDLWindow(40, 20, title="t", wm_class="t", borderless=True, scale=2.0)
        frame = np.zeros((10, 20, 4), np.uint8)
        frame[...] = (200, 100, 50, 255)
        win.push_frame(frame)
        assert win.size() == (40, 20), win.size()
        got = readback(win, 40, 20)
        assert (got[..., :3] == (200, 100, 50)).all(), np.unique(got.reshape(-1, 4), axis=0)
        win.close()
        print("ok")
    """)
    assert out.strip() == "ok"


@pytest.mark.parametrize(
    "w,h,scale,expected",
    [(1280, 720, 2.0, (2560, 1440)), (683, 384, 2.0, (1366, 768)), (3, 3, 0.1, (1, 1)),
     (2560, 1440, 1.0, (2560, 1440))],
)
def test_scaled_size(w, h, scale, expected) -> None:
    assert scaled_size(w, h, scale) == expected


# ---------------------------------------------------------------------------
# DisplayClient._fill: the worker-thread half of the upload, no window
# ---------------------------------------------------------------------------


class _AlphaWindow:
    alpha_active = True


def _client(buf: FrameBuffer, *, alpha: bool):
    from wbb.display.client import DisplayClient

    dc = DisplayClient(buf, alpha=alpha)
    dc._win = _AlphaWindow() if alpha else None  # type: ignore[assignment]
    return dc


def _premultiplied(arr: np.ndarray) -> np.ndarray:
    a = arr[..., 3:4].astype(np.uint16)
    out = arr.copy()
    out[..., :3] = ((arr[..., :3].astype(np.uint16) * a + 127) // 255).astype(np.uint8)
    return out


@pytest.mark.parametrize("alpha", [False, True])
@pytest.mark.parametrize("filtered", [False, True])
def test_fill_writes_final_pixels_into_a_padded_view(shm_name, rng, alpha, filtered) -> None:
    pytest.importorskip("sdl2")
    h, w = 6, 10
    with FrameBuffer(shm_name, w, h) as buf:
        frame_px = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        buf.write(frame_px)
        dc = _client(buf, alpha=alpha)
        texture = np.zeros((h, w + 3, 4), np.uint8)  # rows padded like a texture pitch
        view = texture[:, :w]
        frame = buf.read()
        src = frame_px[::-1].copy() if filtered else None  # a "filter" output
        dc._fill(view, frame, src)
        del frame
        expected = src if src is not None else frame_px
        if alpha:
            expected = _premultiplied(expected)
        np.testing.assert_array_equal(view, expected)
        assert not texture[:, w:].any()  # padding untouched


def test_display_scale_validation(shm_name) -> None:
    pytest.importorskip("sdl2")
    from wbb.display.client import DisplayClient

    with FrameBuffer(shm_name, 4, 4) as buf, pytest.raises(ValueError):
        DisplayClient(buf, scale=0)


def test_window_type_accepts_plain_string(shm_name) -> None:
    pytest.importorskip("sdl2")
    from wbb.display.client import DisplayClient
    from wbb.display.window_type import WindowType

    with FrameBuffer(shm_name, 4, 4) as buf:
        dc = DisplayClient(buf, window_type="notification")  # type: ignore[arg-type]
        assert dc._window_type is WindowType.NOTIFICATION

