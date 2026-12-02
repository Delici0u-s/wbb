"""Shared fixtures.

Tests that need a real X11 display and SDL2 are marked `display` and
skip themselves when either is missing, so `pytest` runs anywhere.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
import uuid

import numpy as np
import pytest


def _have_display() -> bool:
    return bool(os.environ.get("DISPLAY")) and all(
        importlib.util.find_spec(m) is not None for m in ("sdl2", "Xlib")
    )


def _have_chrome() -> bool:
    from wbb.browser import _find_chrome

    try:
        _find_chrome()
    except FileNotFoundError:
        return False
    return True


def _have_electron() -> bool:
    from wbb.electron import ElectronUnavailable, installed_binary

    try:
        return installed_binary() is not None
    except ElectronUnavailable:
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skips = {}
    if not _have_display():
        skips["display"] = pytest.mark.skip(reason="needs an X11 display, PySDL2 and python-xlib")
    if not _have_chrome():
        skips["chrome"] = pytest.mark.skip(reason="needs Chrome/Chromium (or CHROME_PATH)")
    if not _have_electron():
        skips["electron"] = pytest.mark.skip(
            reason="needs Electron installed (python -m wbb.electron install, or WBB_ELECTRON_PATH)"
        )
    for item in items:
        for marker, skip in skips.items():
            if item.get_closest_marker(marker):
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def _backend_under_test(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Tests marked `chrome` test Chrome even where Electron is installed
    (backend="auto" would pick Electron there), and no test inherits what
    "auto" learned in an earlier one."""
    from wbb import browser

    monkeypatch.setattr(browser._AutoState, "electron_failure", None)
    monkeypatch.setattr(browser._AutoState, "hinted", False)
    monkeypatch.setattr(browser._AutoState, "electron_software", False)
    if request.node.get_closest_marker("chrome"):
        monkeypatch.setenv(browser.BACKEND_ENV, "chrome")


@pytest.fixture
def shm_name() -> str:
    """A buffer name no other test (or leftover segment) is using."""
    return f"wbbtest_{uuid.uuid4().hex[:12]}"


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def run_sdl():
    """Run a script in a fresh interpreter and return (stdout lines, stderr).

    SDL's init state, its hints and the forced-visual environment
    variable are all process-global, so window scenarios each need their
    own process. SDL is pinned to the x11 driver (XWayland on a Wayland
    session), the only one where the forced visual applies.
    """

    def run(script: str) -> tuple[list[str], str]:
        out = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
            env={**os.environ, "SDL_VIDEODRIVER": "x11"},
        )
        assert out.returncode == 0, out.stderr
        return out.stdout.split(), out.stderr

    return run
