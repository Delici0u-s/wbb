"""Regression: a closed SDLWindow must stop counting as live.

alpha.prepare() only restarts SDL video (the one way a forced ARGB
visual takes effect once video is up) when no windows are live. A
close() that left its entry behind made every later alpha window in the
process keep whatever visual video was initialised with.
"""

from __future__ import annotations

import pytest

sdl2 = pytest.importorskip("sdl2")

from wbb.display import _window


def _bare_window() -> _window.SDLWindow:
    """An SDLWindow with no SDL resources, so close() runs without a display."""
    w = _window.SDLWindow.__new__(_window.SDLWindow)
    w._layered = None
    w._texture = None
    w.renderer = None
    w.window = None
    return w


def test_close_unregisters_and_is_idempotent() -> None:
    windows = [_bare_window() for _ in range(3)]
    base = _window._live_windows()
    _window._LIVE_WINDOWS.update(windows)
    assert _window._live_windows() == base + 3
    for w in windows:
        w.close()
        w.close()
    assert _window._live_windows() == base


_PRELUDE = """
import logging
logging.basicConfig(level=logging.WARNING)
from wbb.display import _window as W
kw = dict(title="wbb-test", wm_class="wbb-test", borderless=True)
"""


@pytest.mark.display
def test_alpha_window_after_closed_opaque_window_is_alpha(run_sdl) -> None:
    lines, err = run_sdl(_PRELUDE + """
W.SDLWindow(64, 32, alpha=False, **kw).close()
w = W.SDLWindow(64, 32, alpha=True, **kw)
print(w.alpha_active, W._live_windows())
w.close()
print(W._live_windows())
""")
    assert lines == ["True", "1", "0"], err


@pytest.mark.display
def test_second_open_alpha_window_has_no_false_warning(run_sdl) -> None:
    lines, err = run_sdl(_PRELUDE + """
a = W.SDLWindow(64, 32, alpha=True, **kw)
b = W.SDLWindow(64, 32, alpha=True, **kw)
print(a.alpha_active, b.alpha_active)
""")
    assert lines == ["True", "True"], err
    assert "cannot be applied" not in err


@pytest.mark.display
def test_software_renderer_hint_does_not_leak(run_sdl) -> None:
    # An opaque window held open forces the next alpha window onto the
    # 24-bit visual, so it takes the software-renderer retry.
    lines, err = run_sdl(_PRELUDE + """
import ctypes, sdl2
a = W.SDLWindow(64, 32, alpha=False, **kw)
b = W.SDLWindow(64, 32, alpha=True, **kw)
print(b._software_renderer, repr(sdl2.SDL_GetHint(b"SDL_RENDER_DRIVER") or b""))
b.close(); a.close()
c = W.SDLWindow(64, 32, alpha=False, **kw)
info = sdl2.SDL_RendererInfo()
sdl2.SDL_GetRendererInfo(c.renderer, ctypes.byref(info))
print(info.name.decode())
""")
    assert lines[:2] == ["True", "b''"], err
    assert lines[2] != "software", err


@pytest.mark.display
def test_failed_construction_destroys_window_and_unregisters(run_sdl) -> None:
    lines, err = run_sdl(_PRELUDE + """
import sdl2
destroyed = []
real_destroy = sdl2.SDL_DestroyWindow
sdl2.SDL_DestroyWindow = lambda w: (destroyed.append(1), real_destroy(w))
sdl2.SDL_CreateRenderer = lambda *a: None
try:
    W.SDLWindow(64, 32, alpha=False, **kw)
except RuntimeError:
    print("raised")
print(len(destroyed), W._live_windows())
""")
    assert lines == ["raised", "1", "0"], err
