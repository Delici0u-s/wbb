"""
wbb.electron — the runtime behind ``BrowserBridge(backend="electron")``.

The Electron backend renders the page offscreen and hands over raw pixels
(no image encode or decode), which lifts the frame rate past the Chrome
screencast's 60 fps: up to 240 fps, depending on size. Electron is
downloaded once, on first use, and cached; nothing else needs installing.

    python -m wbb.electron install    # fetch it ahead of time (CI, offline prep)
    python -m wbb.electron path       # print the executable in use
"""

from __future__ import annotations

from wbb.electron._fetch import (
    ELECTRON_VERSION,
    ElectronUnavailable,
    cache_dir,
    ensure_electron,
    installed_binary,
    supported,
)

__all__ = [
    "ELECTRON_VERSION",
    "ElectronUnavailable",
    "cache_dir",
    "ensure_electron",
    "installed_binary",
    "supported",
]
