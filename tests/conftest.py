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


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _have_display():
        return
    skip = pytest.mark.skip(reason="needs an X11 display, PySDL2 and python-xlib")
    for item in items:
        if "display" in item.keywords:
            item.add_marker(skip)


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
