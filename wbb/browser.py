"""
BrowserBridge — owns the browser process (headless Chrome or offscreen
Electron, see ``backend``) and its CDP connection.

Frame acquisition model
-----------------------
Chrome's ``Page.startScreencast`` pushes JPEG frames over the CDP
WebSocket as they are rendered — no polling, no screenshot RPC round-
trips. Each push is decoded to RGBA and written into the FrameBuffer.
Electron instead writes raw frames into a shared ring (wbb.electron);
page control (navigate, eval, input, headers) is CDP for both.

Pages never wait for a person on either backend: JS dialogs are answered
(alert dismissed, confirm() false, prompt() null; Electron, which has no
prompt(), throws there) and "leave this page?" never blocks navigate().

Thread model
------------
* The main public API is ``async``; callers drive it from an event loop.
* Internally a single ``asyncio`` task drives the WebSocket connection.
* Parsing and decoding a frame happen in a thread-pool executor so they
  do not block the event loop. Several frames can be in flight at once
  (``screencast_frames_in_flight``); each gets a sequence number on
  arrival and a frame that finishes decoding after a newer one was
  already written is dropped, so the buffer never goes backwards.
* The FrameBuffer write itself runs on the event loop, so there is only
  ever one writer.

GPU
---
``gpu="auto"`` (default) launches Chrome with GPU rasterisation and
checks which renderer it really got; on a software renderer (SwiftShader,
llvmpipe) or a failed launch it restarts Chrome with ``--disable-gpu``.
``bridge.gpu_renderer`` reports what is in use.

Chrome detection
----------------
The library checks common install paths and the PATH for ``google-chrome``,
``chromium``, ``chromium-browser``, and ``chrome``. The first match wins.
Override with ``CHROME_PATH`` env var.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import suppress
from pathlib import Path
from typing import Any, overload

import websockets

from wbb import _compat
from wbb.buffer import FrameBuffer
from wbb.codec import (
    bgra_premultiplied_to_rgba,
    decode_frame,
    parse_and_decode,
    resize_rgba,
    turbojpeg_available,
)
from wbb.frame import Frame

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chrome detection
# ---------------------------------------------------------------------------

_CANDIDATES = [
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "chrome",
]

_PLATFORM_PATHS: dict[str, list[str]] = {
    "darwin": [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ],
}


def _windows_paths() -> tuple[list[Path], list[Path]]:
    """(chrome_like, edge) install locations on Windows.

    Built from the environment rather than hard-coded drive letters:
    Chrome's default *per-user* install (no admin rights) lives under
    %LOCALAPPDATA%, which a fixed Program Files list never finds,
    and Program Files is not always on C:.
    """
    roots = [
        os.environ.get(var)
        for var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
    ]
    bases = [Path(r) for r in roots if r]
    chrome = [
        b / sub / "Application" / "chrome.exe"
        for b in bases
        for sub in (Path("Google/Chrome"), Path("Chromium"))
    ]
    edge = [b / "Microsoft/Edge/Application/msedge.exe" for b in bases]
    return chrome, edge


def _windows_app_path(exe: str) -> str | None:
    """Look `exe` up in the registry's App Paths, where installers register it.

    Catches installs in non-default locations that neither PATH nor the
    fixed directories cover.
    """
    if sys.platform != "win32":
        return None
    import winreg
    key = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, key) as k:
                value, _ = winreg.QueryValueEx(k, None)
        except OSError:
            continue
        if value and Path(value).exists():
            return str(value)
    return None


def _find_chrome() -> str:
    """Locate a Chromium-based browser that speaks CDP.

    Order: CHROME_PATH, then Chrome/Chromium (PATH, platform install
    dirs, Windows registry), and on Windows Microsoft Edge last. Edge is
    Chromium-based and ships with every Windows 10/11 install, so it is
    what makes wbb work out of the box there; it is only picked when no
    Chrome/Chromium exists, and it is logged so the choice is visible.
    Set CHROME_PATH to force a specific browser.
    """
    if env := os.environ.get("CHROME_PATH"):
        return env
    checked: list[str] = []
    for name in _CANDIDATES:
        if found := shutil.which(name):
            return found
    checked.append(f"PATH names {_CANDIDATES}")

    for path in _PLATFORM_PATHS.get(sys.platform, []):
        if Path(path).exists():
            return path
        checked.append(path)

    if sys.platform == "win32":
        chrome_paths, edge_paths = _windows_paths()
        for p in chrome_paths:
            if p.exists():
                return str(p)
            checked.append(str(p))
        if found := _windows_app_path("chrome.exe"):
            return found
        checked.append(r"registry App Paths\chrome.exe")

        edge = shutil.which("msedge") or _windows_app_path("msedge.exe")
        if edge is None:
            edge = next((str(p) for p in edge_paths if p.exists()), None)
        if edge is not None:
            log.info(
                "Chrome/Chromium not found; using Microsoft Edge (%s). Set "
                "CHROME_PATH to use a different browser.",
                edge,
            )
            return edge
        checked.append("Microsoft Edge (PATH, registry, install dirs)")

    raise FileNotFoundError(
        "Chrome/Chromium not found. Install it or set the CHROME_PATH "
        "environment variable. Checked:\n  " + "\n  ".join(checked)
    )


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

#: Values accepted for BrowserBridge(gpu=...).
GPU_MODES = ("auto", "on", "off")

#: Flags that put Chrome's rasteriser on the real GPU, per platform. On
#: Linux, dropping --disable-gpu alone still lands on SwiftShader; ANGLE
#: over EGL reaches the driver. Elsewhere Chrome's default GPU path is used.
_GPU_ARGS: dict[str, list[str]] = {
    "linux": ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist"],
}
_GPU_ARGS_DEFAULT = ["--ignore-gpu-blocklist"]

#: Keep the page's timers running at full rate, as Puppeteer does. Headless
#: Chrome on macOS treats its page as a hidden tab and throttles timers to
#: once a second; `_keep_page_visible` handles the rest (animation frames).
_FOREGROUND_ARGS = [
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
]

#: Substrings (lowercase) of WebGL renderer names that mean "software".
_SOFTWARE_RENDERERS = ("swiftshader", "llvmpipe", "softpipe", "software", "basic render")

_RENDERER_JS = """(() => {
  try {
    const gl = document.createElement('canvas').getContext('webgl');
    if (!gl) return null;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    return gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  } catch (e) { return null; }
})()"""


def _gpu_args(platform: str = sys.platform) -> list[str]:
    for prefix, args in _GPU_ARGS.items():
        if platform.startswith(prefix):
            return list(args)
    return list(_GPU_ARGS_DEFAULT)


_MISSING_LIBRARY = "error while loading shared libraries:"


class BrowserExited(RuntimeError):
    """The browser process exited before it was ready."""

    def __init__(self, message: str, missing_libraries: list[str]) -> None:
        super().__init__(message)
        #: System libraries the browser could not load (empty if that was
        #: not the reason). No retry helps until they are installed.
        self.missing_libraries = missing_libraries


def _missing_libraries(exe: str, output: list[str]) -> list[str]:
    """Every library `exe` cannot load: all of them from ldd when it is
    available (glibc systems), else the one the loader reported."""
    reported = [
        line.split(_MISSING_LIBRARY)[1].split(":")[0].strip()
        for line in output
        if _MISSING_LIBRARY in line
    ]
    ldd = shutil.which("ldd")
    if not reported or ldd is None:
        return reported
    try:
        out = subprocess.run([ldd, exe], capture_output=True, text=True, check=False).stdout
    except OSError:
        return reported
    found = [line.split("=>")[0].strip() for line in out.splitlines() if "not found" in line]
    return found or reported


def _launch_failure(name: str, exe: str, code: int, output: list[str]) -> BrowserExited:
    """Why the browser exited before it was ready, in the user's terms."""
    msg = f"{name} exited (code {code}) before it was ready"
    missing = _missing_libraries(exe, output)
    if missing:
        msg += (
            f": missing system libraries {', '.join(missing)}. Install them with "
            "the system's package manager"
            + (", or use backend='chrome'" if name == "Electron" else "")
        )
    if output:
        msg += ". Its output:\n  " + "\n  ".join(output)
    return BrowserExited(msg, missing)


def _is_software_renderer(renderer: str | None) -> bool:
    if not renderer:
        return True
    name = renderer.lower()
    return any(s in name for s in _SOFTWARE_RENDERERS)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

#: Values accepted for BrowserBridge(backend=...).
BACKENDS = ("auto", "chrome", "electron")
#: Environment variable that decides what backend="auto" means for the
#: whole process ("chrome" or "electron"), without touching the code.
BACKEND_ENV = "WBB_BACKEND"

#: The Electron backend's main-process script (shipped with wbb).
_ELECTRON_MAIN = Path(__file__).resolve().parent / "electron" / "main.js"
#: Electron's offscreen rendering accepts frame rates up to this.
_ELECTRON_MAX_FPS = 240
#: Electron ring slots when screencast_frames_in_flight is not given.
#: Electron delivers frames in bursts; 6 slots absorb them (measured at
#: 720p: 3 slots 121 fps, 6 slots 146 fps). They cost memory only: the
#: frame rate itself is set by screencast_max_fps.
_DEFAULT_ELECTRON_SLOTS = 6
#: How long Electron may take to connect its frame socket after launch.
_ELECTRON_CONNECT_TIMEOUT = 10.0
#: Electron without a GPU. Its plain software path (--disable-gpu) is the
#: cheapest renderer measured (720p at 30 fps: ~0.4 cores, Chrome's 1.2–1.7)
#: but its offscreen frames are always opaque. Transparent pages therefore
#: use the GPU pipeline drawn by SwiftShader instead: correct alpha, but
#: ~4 cores, which is why backend="auto" prefers Chrome for transparent
#: pages on a machine without a GPU. WebGL is off on both, as in headless
#: Chrome without a GPU.
_ELECTRON_SOFTWARE_ARGS = ["--disable-gpu"]
_ELECTRON_SOFTWARE_ALPHA_ARGS = ["--use-angle=swiftshader"]
#: Environment variables that would stop Electron from starting as an app
#: (ELECTRON_RUN_AS_NODE is set inside VS Code and other Electron apps'
#: child processes, and turns the Electron binary into plain Node).
_ELECTRON_ENV_DROP = ("ELECTRON_RUN_AS_NODE",)
#: How long the browser may take to print its DevTools URL after launch.
_LAUNCH_TIMEOUT = 30.0
#: JS dialog types wbb accepts (all others are dismissed): leaving a page
#: must never block navigate().
_ACCEPTED_DIALOGS = ("beforeunload",)
#: Headless Chrome's user-agent product token, and what it is sent as.
_HEADLESS_UA_TOKEN = "HeadlessChrome/"
_PLAIN_UA_TOKEN = "Chrome/"
#: Lines of the browser's own output kept to explain a failed launch.
_LAUNCH_OUTPUT_LINES = 20


class _AutoState:
    """What backend="auto" learned in this process."""

    #: Why Electron failed to start, once it has: later "auto" bridges then
    #: go straight to Chrome instead of failing (and waiting) again.
    electron_failure: str | None = None
    #: The "install Electron" tip is logged once per process.
    hinted = False
    #: Electron found no GPU here (it then renders in software).
    electron_software = False


def _chrome_available() -> bool:
    try:
        _find_chrome()
    except FileNotFoundError:
        return False
    return True


def _electron_costs_more(transparent: bool, gpu: str) -> bool:
    """Whether Electron would render this in its expensive software mode
    (transparent page, no GPU), where Chrome uses less CPU."""
    return transparent and (gpu == "off" or _AutoState.electron_software)


def _auto_backend(transparent: bool = False, gpu: str = "auto") -> str:
    """The backend "auto" stands for on this machine, right now.

    Electron when it is already installed (it renders with a third of the
    CPU and goes past 60 fps); otherwise Chrome, with a one-time tip on how
    to get Electron; with no Chrome either, Electron, downloaded once.
    Chrome also for transparent pages on a machine without a GPU.
    """
    from wbb.electron import ElectronUnavailable, installed_binary, supported

    if env := os.environ.get(BACKEND_ENV):
        if env not in BACKENDS:
            raise ValueError(f"{BACKEND_ENV} must be one of {BACKENDS}, got {env!r}")
        if env != "auto":
            return env
    electron_supported = supported()
    if _electron_costs_more(transparent, gpu) and _chrome_available():
        return "chrome"
    if electron_supported and _AutoState.electron_failure is None:
        try:
            if installed_binary() is not None:
                return "electron"
        except ElectronUnavailable as exc:  # WBB_ELECTRON_PATH points nowhere
            log.warning("%s; using Chrome", exc)
            return "chrome"
    if _chrome_available():
        if electron_supported and _AutoState.electron_failure is None and not _AutoState.hinted:
            _AutoState.hinted = True
            log.warning(
                "wbb is rendering with Chrome. The Electron backend uses about a "
                "third of the CPU and reaches 140+ fps; install it once with "
                "`%s -m wbb.electron install` (~120 MB) and wbb uses it "
                "automatically. Pass backend='chrome' to keep Chrome and hide this.",
                Path(sys.executable).name,
            )
        return "chrome"
    if electron_supported and _AutoState.electron_failure is None:
        log.warning("No Chrome/Chromium found; using the Electron backend instead.")
        return "electron"
    reason = (
        f"Electron failed to start earlier: {_AutoState.electron_failure}"
        if _AutoState.electron_failure
        else "and there is no Electron build for this machine"
    )
    raise FileNotFoundError(
        "Chrome/Chromium not found (install it or set CHROME_PATH), " + reason
    )


# ---------------------------------------------------------------------------
# Screencast message sniffing
# ---------------------------------------------------------------------------

#: The method key of a screencast frame event, as it appears in the raw
#: JSON. Frames are by far the largest messages, so they are recognised
#: without parsing and parsed on the decode thread instead of the loop.
_FRAME_MARKER = '"method":"Page.screencastFrame"'
#: How far from either end of a message the marker is looked for. The
#: image payload sits in between, so the method key is near one end
#: whatever order Chrome writes the keys in.
_FRAME_MARKER_WINDOW = 256


def _is_frame_message(raw: str) -> bool:
    return (
        _FRAME_MARKER in raw[:_FRAME_MARKER_WINDOW]
        or _FRAME_MARKER in raw[-_FRAME_MARKER_WINDOW:]
    )


# ---------------------------------------------------------------------------
# Event hook registry
# ---------------------------------------------------------------------------

EventCallback = Callable[..., Coroutine[Any, Any, None] | None]


class _HookRegistry:
    def __init__(self) -> None:
        self._hooks: dict[str, list[EventCallback]] = {}

    def register(self, event: str, cb: EventCallback) -> None:
        self._hooks.setdefault(event, []).append(cb)

    async def fire(self, event: str, **kwargs: Any) -> None:
        # One raising callback must not take out the CDP recv loop, which
        # is what happened before: fire() is awaited inline from
        # _recv_loop, so an exception here killed the socket drain and
        # every pending _send() hung forever with no error anywhere.
        for cb in self._hooks.get(event, []):
            try:
                result = cb(**kwargs)
                if asyncio.iscoroutine(result):
                    await result
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Error in %r event hook %r", event, cb)


# ---------------------------------------------------------------------------
# BrowserBridge
# ---------------------------------------------------------------------------


class BrowserBridge:
    """
    Owns a headless Chrome instance and exposes it as an async Python API.

    Parameters
    ----------
    buffer:
        The :class:`FrameBuffer` that receives rendered frames.
    width, height:
        Viewport dimensions.
    screencast_quality:
        JPEG quality (1–100) for the CDP screencast stream.
    screencast_max_fps:
        Upper bound on frames per second; 0 for no cap. Enforced by
        spacing the screencast acknowledgements in wall-clock time, so a
        page that paints rarely still delivers every frame it produces.
        (Chrome's own ``everyNthFrame`` counts compositor frames instead,
        which silently starves static pages; it is only used on the
        legacy ``ack_after_write=False`` path.)
    screencast_frames_in_flight:
        How many frames Chrome may have sent but not yet had acknowledged
        (CDP ``maxFramesInFlight``). Chrome encodes in-flight frames in
        parallel and wbb decodes them in parallel, so a higher value
        raises the frame rate at large sizes at the cost of more CPU.
        ``None`` keeps Chrome's default (3).
    capture_scale:
        Frames are captured at this fraction of the viewport (1.0 = full
        size), while the page is still laid out at full size. 0.5 sends a
        quarter of the pixels: Chrome encodes less and wbb decodes less,
        which saves a lot of CPU. Size the FrameBuffer to
        ``capture_size`` and show it with ``DisplayClient(scale=1 /
        capture_scale)`` for a full-size window (upscaled on the GPU).
    backend:
        ``"auto"`` (default): Electron if it is installed, else Chrome (and
        Electron, downloaded once, when there is no Chrome either); if
        Electron fails to start, Chrome. The ``WBB_BACKEND`` environment
        variable can pin what "auto" means. ``"chrome"``: headless
        Chrome/Chromium from the system, frames from the CDP screencast
        (at most 60 fps; JPEG or PNG encoded by Chrome, decoded here).
        ``"electron"``: Electron's offscreen rendering, raw frames with
        alpha and no encode/decode, up to 240 fps (``screencast_max_fps``;
        0 means 240), at about a third of Chrome's CPU. Downloaded once on
        first use and cached (see ``wbb.electron``).
        ``screencast_format``/``screencast_quality`` do not apply to it;
        ``transparent_background`` does. ``backend`` tells which one runs.
    gpu:
        ``"auto"`` (default): render on the GPU when Chrome can reach a
        real one, otherwise fall back to software. ``"on"``: require the
        GPU and raise if only a software renderer is available.
        ``"off"``: always software (``--disable-gpu``).
    enable_input:
        If False, all ``click`` / ``key`` / ``type`` methods raise.
        Setting this explicitly to True enables input; False disables
        it; None (default) enables it.
    headless_args:
        Extra browser command-line switches (Chromium switches; Electron
        accepts most of them too).
    """

    def __init__(
        self,
        buffer: FrameBuffer,
        *,
        width: int = 1280,
        height: int = 720,
        screencast_quality: int = 80,
        screencast_max_fps: int = 30,
        enable_input: bool | None = None,
        headless_args: list[str] | None = None,
        extra_headers: dict[str, str] | None = None,
        screencast_format: str = "jpeg",
        transparent_background: bool = False,
        ack_after_write: bool = True,
        screencast_frames_in_flight: int | None = None,
        gpu: str = "auto",
        capture_scale: float = 1.0,
        backend: str = "auto",
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        self._backend_choice = backend
        #: The backend actually running; "auto" is resolved by start().
        self._backend = backend
        self._electron: Any = None  # wbb.electron._channel.FrameChannel while running
        if screencast_format not in ("jpeg", "png"):
            raise ValueError(f"screencast_format must be 'jpeg' or 'png', got {screencast_format!r}")
        if not 0 < capture_scale <= 1:
            raise ValueError(f"capture_scale must be in (0, 1], got {capture_scale!r}")
        self._capture_scale = capture_scale
        if gpu not in GPU_MODES:
            raise ValueError(f"gpu must be one of {GPU_MODES}, got {gpu!r}")
        if screencast_frames_in_flight is not None and screencast_frames_in_flight < 1:
            raise ValueError(
                f"screencast_frames_in_flight must be >= 1 or None, got {screencast_frames_in_flight!r}"
            )
        self._gpu = gpu
        self._gpu_renderer: str | None = None
        self._frames_in_flight = screencast_frames_in_flight
        self._buf = buffer
        self._width = width
        self._height = height
        self._sq = screencast_quality
        self._sfps = screencast_max_fps
        self._input_enabled = enable_input is not False
        self._extra_args = headless_args or []
        self._screencast_format = screencast_format
        self._transparent = transparent_background
        self._ack_after_write = ack_after_write and not _compat.LEGACY_ACK
        self._min_screencast_interval = (
            1.0 / screencast_max_fps if screencast_max_fps and self._ack_after_write else 0.0
        )
        self._next_ack_at = 0.0
        # Frame ordering: sequence numbers are assigned on arrival (in
        # socket order, on the loop); a frame whose decode finishes after a
        # newer one was written is dropped rather than written over it.
        self._frame_seq = 0
        self._last_written_seq = 0
        self._stale_dropped = 0
        if backend == "chrome":
            self._warn_if_jpeg_transparency()

        # Header groups: id -> {header_name: value, ...}. Re-merged and
        # pushed to CDP as a single Network.setExtraHTTPHeaders call on
        # every add/remove, since the protocol has no incremental API.
        self._header_groups: dict[str, dict[str, str]] = {}
        if extra_headers:
            self._header_groups["__initial__"] = dict(extra_headers)

        self._proc: subprocess.Popen[bytes] | None = None
        self._ws: websockets.ClientConnection | None = None
        self._cmd_id = 0
        self._session_id: str | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._hooks = _HookRegistry()
        self._recv_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._running = False
        self._drainer: threading.Thread | None = None
        self._warn_if_buffer_mismatch()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def backend(self) -> str:
        """The backend in use ("chrome" or "electron"); "auto" before start()."""
        return self._backend

    def _warn_if_jpeg_transparency(self) -> None:
        if self._transparent and self._screencast_format != "png":
            log.warning(
                "transparent_background=True with screencast_format=%r: JPEG has "
                "no alpha channel, so every decoded pixel will be opaque. Use "
                "screencast_format='png'.",
                self._screencast_format,
            )

    async def _launch_backend(self) -> None:
        """Launch the chosen backend; "auto" falls back from Electron to Chrome."""
        auto = self._backend_choice == "auto"
        if auto:
            self._backend = _auto_backend(self._transparent, self._gpu)
            if self._backend == "chrome":
                self._warn_if_jpeg_transparency()
        if not (auto and self._backend == "electron"):
            await self._launch_checking_gpu()
            return
        try:
            await self._launch_checking_gpu()
        except Exception as exc:
            await self.stop()
            _AutoState.electron_failure = str(exc) or type(exc).__name__
            if not _chrome_available():
                raise
            log.warning(
                "Electron failed to start, so wbb uses Chrome for the rest of this "
                "process. Reason: %s",
                _AutoState.electron_failure,
            )
            self._backend = "chrome"
            self._warn_if_jpeg_transparency()
            await self._launch_checking_gpu()
            return
        if self._gpu_renderer is None:
            if self._gpu != "off":  # found no GPU, rather than told not to use one
                _AutoState.electron_software = True
            if _electron_costs_more(self._transparent, self._gpu) and _chrome_available():
                log.info(
                    "No GPU for Electron; a transparent page costs less CPU in "
                    "Chrome, so wbb uses Chrome here."
                )
                await self.stop()
                self._backend = "chrome"
                self._warn_if_jpeg_transparency()
                await self._launch_checking_gpu()

    async def start(self) -> None:
        """Launch the browser, connect the CDP WebSocket, start the screencast."""
        await self._launch_backend()

        if self._header_groups:
            await self._push_headers()

        if self._transparent:
            # Documented for Page.captureScreenshot; whether the screencast
            # path honours it is NOT confirmed here — see the open questions.
            # It is a cheap call either way and does nothing harmful if the
            # screencast ignores it.
            await self._send(
                "Emulation.setDefaultBackgroundColorOverride",
                color={"r": 0, "g": 0, "b": 0, "a": 0},
            )

        if self._backend == "electron":
            # The offscreen window's size and zoom set the viewport, and it
            # paints on its own; there is no screencast to start.
            return

        # Set viewport
        await self._send(
            "Emulation.setDeviceMetricsOverride",
            width=self._width,
            height=self._height,
            deviceScaleFactor=1,
            mobile=False,
        )

        # Start screencast
        await self._start_screencast()

    async def _launch_checking_gpu(self) -> None:
        """Launch Chrome per the `gpu` mode, verifying the renderer."""
        if self._gpu == "off":
            await self._launch(use_gpu=False)
            return
        try:
            await self._launch(use_gpu=True)
            renderer = await self.eval(_RENDERER_JS)
        except Exception as exc:
            if isinstance(exc, BrowserExited) and exc.missing_libraries:
                await self.stop()  # no GPU setting fixes that
                raise
            if self._gpu == "on":
                await self.stop()
                raise RuntimeError(
                    f"gpu='on': {self._process_name} failed to start with the GPU: {exc}"
                ) from exc
            log.info(
                "GPU launch failed (%s); restarting %s without the GPU", exc, self._process_name
            )
            await self.stop()
            await self._launch(use_gpu=False)
            return
        if _is_software_renderer(renderer):
            if self._gpu == "on":
                await self.stop()
                raise RuntimeError(
                    f"gpu='on' but {self._process_name} only has a software renderer ({renderer!r})"
                )
            log.info(
                "No hardware GPU renderer (%r); restarting %s without the GPU",
                renderer,
                self._process_name,
            )
            await self.stop()
            await self._launch(use_gpu=False)
            return
        self._gpu_renderer = renderer
        log.info("%s renders on the GPU: %s", self._process_name, renderer)

    async def _launch(self, *, use_gpu: bool) -> None:
        """Start Chrome, connect, and attach to its page target."""
        self._session_id = None
        self._gpu_renderer = None
        if self._backend == "electron":
            args = await self._electron_args(use_gpu)
        else:
            args = [
                _find_chrome(),
                "--headless=new",
                "--no-sandbox",
                *(_gpu_args() if use_gpu else ["--disable-gpu"]),
                "--disable-dev-shm-usage",
                *_FOREGROUND_ARGS,
                f"--window-size={self._width},{self._height}",
                "--remote-debugging-port=0",  # OS-assigned port
            ]
            # Note: --default-background-color= is deliberately NOT passed.
            # Its value format is undocumented, it is a Blink switch rather
            # than a browser one, and passing it correlated with Chrome
            # failing to publish a page target at all. The documented path is
            # Emulation.setDefaultBackgroundColorOverride, sent below once
            # the session is attached.
            args += ["about:blank", *self._extra_args]
        env = None
        if self._backend == "electron":
            env = {k: v for k, v in os.environ.items() if k not in _ELECTRON_ENV_DROP}
        log.debug("Launching: %s", " ".join(args))
        # Popen only forks/execs; nothing here waits on the child.
        self._proc = subprocess.Popen(  # noqa: ASYNC220
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        # Wait for the browser to print its DevTools URL. Killing it on a
        # timeout ends the read in the executor thread too.
        try:
            ws_url = await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(None, self._read_devtools_url),
                timeout=_LAUNCH_TIMEOUT,
            )
        except asyncio.TimeoutError:
            self._proc.kill()
            raise RuntimeError(
                f"{self._process_name} printed no DevTools URL within {_LAUNCH_TIMEOUT:g} s"
            ) from None
        log.debug("DevTools URL: %s", ws_url)

        # From here on nobody reads Chrome's pipes. A 64 KiB pipe buffer
        # fills in seconds on a page that logs, and Chrome then blocks in
        # write() forever — the browser appears to freeze with no error.
        # Drain both pipes into the logger for the process's lifetime.
        self._start_pipe_drain()

        self._ws = await websockets.connect(ws_url, max_size=None)
        self._running = True
        self._recv_task = asyncio.create_task(self._recv_loop(), name="cdp-recv")

        # Discover the page target Chrome created for "about:blank" and
        # attach to it with a flattened session, so Page.*/Runtime.*/Input.*
        # commands have somewhere to land.
        page_target = await self._await_page_target()
        attach_result = await self._send(
            "Target.attachToTarget",
            targetId=page_target["targetId"],
            flatten=True,
        )
        self._session_id = attach_result["sessionId"]

        # Enable domains
        await self._send("Page.enable")
        await self._send("Runtime.enable")
        await self._send("Network.enable")
        await self._send("Target.setDiscoverTargets", discover=True)
        if self._backend == "chrome":
            await self._hide_headless_user_agent()
            await self._keep_page_visible()
        if self._electron is not None:
            try:
                await asyncio.wait_for(
                    self._electron.connected.wait(), timeout=_ELECTRON_CONNECT_TIMEOUT
                )
            except asyncio.TimeoutError:
                raise RuntimeError(
                    "Electron started but never connected its frame channel; run with "
                    "logging at DEBUG to see its output."
                ) from None

    async def _hide_headless_user_agent(self) -> None:
        """Send Chrome's normal user agent instead of "HeadlessChrome/...",
        which some sites refuse (the Electron backend does the same)."""
        try:
            version = await self._send("Browser.getVersion")
            ua = str(version.get("userAgent", ""))
            if _HEADLESS_UA_TOKEN in ua:
                await self._send(
                    "Emulation.setUserAgentOverride",
                    userAgent=ua.replace(_HEADLESS_UA_TOKEN, _PLAIN_UA_TOKEN),
                )
        except Exception as exc:  # cosmetic; never worth failing a launch over
            log.debug("could not override the headless user agent: %s", exc)

    async def _keep_page_visible(self) -> None:
        """Make the page count as visible and focused.

        Headless Chrome on macOS reports its page as hidden: requestAnimationFrame
        runs once and stops, so the screencast sends nothing after the first
        frames (seen on macOS CI). Focus emulation makes it visible on every
        platform; Playwright does the same."""
        try:
            await self._send("Emulation.setFocusEmulationEnabled", enabled=True)
        except Exception as exc:
            log.warning("could not mark the page visible; on macOS it may not animate: %s", exc)

    async def _electron_args(self, use_gpu: bool) -> list[str]:
        """Fetch Electron if needed, open the frame channel, build the command line."""
        from wbb.electron import ensure_electron
        from wbb.electron._channel import FrameChannel

        exe = await asyncio.get_running_loop().run_in_executor(None, ensure_electron)
        if self._electron is not None:
            await self._electron.close()
        cw, ch = self.capture_size
        self._electron = FrameChannel(
            self._frames_in_flight or _DEFAULT_ELECTRON_SLOTS,
            cw * ch * 4,
            self._on_electron_announce,
        )
        await self._electron.start()
        config = {
            **self._electron.config(),
            "width": cw,
            "height": ch,
            "zoom": self._capture_scale,
            "fps": min(self._sfps, _ELECTRON_MAX_FPS) if self._sfps else _ELECTRON_MAX_FPS,
            "transparent": self._transparent,
        }
        args = [
            str(exe),
            "--no-sandbox",
            "--remote-debugging-port=0",
            # Frames are exactly the window size, whatever the screen's scale.
            "--force-device-scale-factor=1",
            # Containers often give /dev/shm only 64 MB (as for Chrome).
            "--disable-dev-shm-usage",
        ]
        if sys.platform.startswith("linux"):
            # No display connection at all: works without X11/Wayland, and
            # nothing can ever appear on screen or take focus. Measured as
            # fast as rendering through the desktop's display.
            args.append("--ozone-platform=headless")
        if not use_gpu:
            args += _ELECTRON_SOFTWARE_ALPHA_ARGS if self._transparent else _ELECTRON_SOFTWARE_ARGS
        return [*args, *self._extra_args, str(_ELECTRON_MAIN), f"--wbb-config={json.dumps(config)}"]

    async def _start_screencast(self) -> None:
        # everyNthFrame counts *compositor* frames, not wall-clock time,
        # and a page that stops animating stops producing them. With
        # screencast_max_fps=10 that becomes everyNthFrame=6, so a static
        # page which paints two or three times on load and then goes
        # quiet never reaches the sixth frame and the screencast delivers
        # nothing at all — the page looks like it never loaded.
        #
        # Where ack pacing is available (ack_after_write, the default)
        # ask for every frame and rate-limit by delaying the ack instead:
        # Chrome will not send the next frame until we ack, so the cap is
        # enforced in wall-clock time and a static page still delivers
        # the frames it does produce. everyNthFrame is only used on the
        # legacy pipelined path, where there is no ack to delay.
        every_nth = 1
        if not self._ack_after_write:
            every_nth = max(1, round(60 / self._sfps)) if self._sfps else 1
        params: dict[str, Any] = {
            "format": self._screencast_format,
            "maxWidth": self.capture_size[0],
            "maxHeight": self.capture_size[1],
            "everyNthFrame": every_nth,
        }
        if self._frames_in_flight is not None:
            params["maxFramesInFlight"] = self._frames_in_flight
        if self._screencast_format == "jpeg":
            # quality is meaningless for PNG; CDP ignores it, but sending
            # it anyway makes the log confusing when debugging a
            # transparency problem.
            params["quality"] = self._sq
        if self._screencast_format == "png" and turbojpeg_available():
            log.debug(
                "screencast_format='png': the libjpeg-turbo fast path does not "
                "apply; decode goes through OpenCV if installed, else Pillow."
            )
        await self._send("Page.startScreencast", **params)

    async def _restart_screencast(self) -> None:
        """Stop and restart the screencast against the current page/viewport.

        Used by the pool on reuse: a bridge that was paused on
        about:blank needs its screencast re-pointed at the new viewport
        and re-started so the new consumer actually receives pushes.
        """
        if self._electron is not None:
            self._electron.pause(False)
            return
        with suppress(Exception):
            await self._send("Page.stopScreencast")
        await self._start_screencast()

    async def _pause_frames(self) -> None:
        """Stop delivering frames until _restart_screencast() (pool release)."""
        if self._electron is not None:
            self._electron.pause(True)
            return
        with suppress(Exception):
            await self._send("Page.stopScreencast")

    def _clear_hooks(self) -> None:
        """Drop all registered event callbacks.

        The pool calls this on release so a reused bridge doesn't keep
        firing the previous owner's ``frame``/``load``/etc. callbacks at
        the next, unrelated consumer.
        """
        self._hooks = _HookRegistry()

    async def _await_page_target(self, timeout: float = 10.0) -> dict[str, Any]:
        """Poll Target.getTargets until Chrome's initial page target exists.

        The page target for the startup URL is not always present the
        instant the DevTools socket accepts a connection — Chrome
        publishes the browser target first. A bare
        `next(t for t in ... if t["type"] == "page")` therefore raises
        StopIteration, which inside a coroutine surfaces as the useless
        `RuntimeError: coroutine raised StopIteration`.
        """
        deadline = time.monotonic() + timeout
        delay = 0.02
        last: list[dict[str, Any]] = []
        while True:
            targets = await self._send("Target.getTargets")
            last = targets.get("targetInfos", [])
            for t in last:
                if t.get("type") == "page":
                    return t
            if time.monotonic() >= deadline:
                kinds = sorted({t.get("type", "?") for t in last})
                raise RuntimeError(
                    f"Chrome exposed no page target within {timeout:.0f}s "
                    f"(saw: {', '.join(kinds) or 'nothing'}). Chrome may have "
                    f"rejected a command-line flag; run with logging at DEBUG "
                    f"to see its stderr."
                )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 0.25)

    def _start_pipe_drain(self) -> None:
        """Consume Chrome's stdout/stderr so its pipe buffers never fill."""

        def _drain() -> None:
            proc = self._proc
            if proc is None:
                return
            for stream, level in ((proc.stderr, logging.DEBUG), (proc.stdout, logging.DEBUG)):
                if stream is None:
                    continue
                try:
                    for line in stream:
                        log.log(level, "chrome: %s", line.decode(errors="replace").rstrip())
                except Exception:
                    return

        self._drainer = threading.Thread(
            target=_drain, name="wbb-chrome-drain", daemon=True
        )
        self._drainer.start()

    @property
    def _process_name(self) -> str:
        return "Electron" if self._backend == "electron" else "Chrome"

    def _read_devtools_url(self) -> str:
        """Parse the browser's stderr for 'DevTools listening on ws://...'.

        If it exits first, the error carries the end of its output (the
        actual reason, e.g. a missing system library).
        """
        assert self._proc and self._proc.stderr
        tail: list[str] = []
        for line in self._proc.stderr:
            decoded = line.decode(errors="replace")
            if "DevTools listening on" in decoded:
                url: str = decoded.split("DevTools listening on")[-1].strip()
                return url
            if decoded.strip():
                tail = [*tail, decoded.rstrip()][-_LAUNCH_OUTPUT_LINES:]
        code = self._proc.wait()
        exe = self._proc.args[0] if isinstance(self._proc.args, list) else str(self._proc.args)
        raise _launch_failure(self._process_name, str(exe), code, tail)

    def _fail_pending(self, exc: BaseException) -> None:
        """Resolve every outstanding _send() future with *exc*.

        Without this a socket close (Chrome crashed, tab closed, stop()
        called) leaves every `await self._send(...)` parked forever with
        no exception and no timeout — the single worst failure mode in
        this file, because it looks like a hang, not an error.
        """
        pending, self._pending = self._pending, {}
        for fut in pending.values():
            if fut.done():
                continue
            fut.set_exception(exc)
            # Read it back so asyncio does not print "Future exception was
            # never retrieved" at GC time for a command whose awaiter was
            # already cancelled — the common shape on Ctrl-C, where the
            # traceback shown points confusingly at _recv_loop rather than
            # at whatever issued the command. An awaiter that is still
            # alive gets the exception exactly as before.
            fut.exception()
        if pending:
            log.debug("failed %d pending CDP command(s): %r", len(pending), exc)

    async def stop(self) -> None:
        """Stop the screencast, close the WebSocket, terminate Chrome.

        Safe to call after a failed start(): a Chrome process that was
        spawned before the failure is still terminated, where the old
        `if not self._running: return` guard leaked it.
        """
        was_running = self._running
        self._running = False
        if was_running:
            with suppress(Exception):
                await self._send("Page.stopScreencast")
        # Drain any in-flight screencast decode/write tasks so we don't
        # cancel a FrameBuffer write half-done. Bounded — screencast is
        # stopped, so no new ones arrive; give them a moment to finish.
        if self._bg_tasks:
            with suppress(Exception):
                await asyncio.wait(set(self._bg_tasks), timeout=2)
        if self._recv_task:
            self._recv_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._recv_task
        self._fail_pending(RuntimeError("BrowserBridge stopped"))
        if self._ws:
            await self._ws.close()
        if self._proc:
            self._proc.terminate()
            loop = asyncio.get_running_loop()
            try:
                await asyncio.wait_for(loop.run_in_executor(None, self._proc.wait), timeout=5)
            except asyncio.TimeoutError:
                self._proc.kill()
                # Still need to reap the zombie, but don't let a stuck
                # kill() hang shutdown forever — cap it too.
                with suppress(Exception):
                    await asyncio.wait_for(loop.run_in_executor(None, self._proc.wait), timeout=2)
        if self._electron is not None:
            await self._electron.close()
            self._electron = None

    async def __aenter__(self) -> BrowserBridge:  # noqa: PYI034 (no typing.Self on 3.10)
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    # ------------------------------------------------------------------
    # CDP plumbing
    # ------------------------------------------------------------------

    async def send_cdp(self, method: str, **params: Any) -> Any:
        """Send a raw CDP command on this bridge's session and await its result.

        The escape hatch for anything the typed API does not cover
        (Emulation.*, Animation.*, a newer CDP method than this release
        knows about). Same session, same id space, same error mapping as
        every internal call — previously the only way to do this was to
        reach into the private `_send`.

        Raises RuntimeError with Chrome's message on a CDP error, or if
        the connection closes while the command is outstanding.
        """
        if not self._running:
            raise RuntimeError("BrowserBridge is not running; call start() first")
        return await self._send(method, **params)

    async def _send(self, method: str, **params: Any) -> Any:
        self._cmd_id += 1
        cid = self._cmd_id
        payload: dict[str, Any] = {"id": cid, "method": method, "params": params}
        if self._session_id is not None:
            payload["sessionId"] = self._session_id
        msg = json.dumps(payload)
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[cid] = fut
        assert self._ws
        await self._ws.send(msg)
        return await fut

    async def _send_nowait(self, method: str, **params: Any) -> None:
        """Fire-and-forget CDP send for commands whose response we never
        consume (currently just Page.screencastFrameAck, sent once per
        frame). Unlike ``_send`` this allocates no Future and registers
        no pending entry — it just awaits the websocket write. The
        command still carries an ``id`` so Chrome's reply is well-formed;
        ``_recv_loop`` finds no pending Future for it and drops it.

        Awaited from inside the per-event dispatch task that's already
        running, so it adds no *second* task per frame the way the old
        ``create_task(self._send("...Ack"))`` did.
        """
        self._cmd_id += 1
        payload: dict[str, Any] = {
            "id": self._cmd_id,
            "method": method,
            "params": params,
        }
        if self._session_id is not None:
            payload["sessionId"] = self._session_id
        msg = json.dumps(payload)
        assert self._ws
        await self._ws.send(msg)

    async def _recv_loop(self) -> None:
        assert self._ws
        try:
            await self._recv_loop_inner()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # socket error, protocol error, anything
            log.debug("CDP recv loop ended: %r", exc)
            self._fail_pending(exc)
            return
        # Normal iterator exhaustion == the socket closed.
        self._fail_pending(RuntimeError("CDP connection closed"))

    async def _recv_loop_inner(self) -> None:
        assert self._ws
        async for raw in self._ws:
            if self._ack_after_write and isinstance(raw, str) and _is_frame_message(raw):
                # Parsed on the decode thread, not here: a large PNG frame's
                # JSON parse alone costs milliseconds.
                self._frame_seq += 1
                self._fire_and_forget(self._on_screencast_frame(raw, self._frame_seq))
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if "id" in msg:
                fut = self._pending.pop(msg["id"], None)
                if fut and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(msg["error"].get("message", "CDP error")))
                    else:
                        fut.set_result(msg.get("result", {}))
            elif "method" in msg:
                method = msg["method"]
                params = msg.get("params", {})
                if method == "Page.screencastFrame":
                    # Decode is CPU work handed to an executor and must
                    # not block draining the socket, so this one event
                    # gets its own task. Track it so teardown can await
                    # in-flight frames instead of orphaning them.
                    self._frame_seq += 1
                    self._fire_and_forget(self._on_screencast_frame(params, self._frame_seq))
                else:
                    # Navigate/load/console/error hooks are cheap and
                    # already-async; await them inline rather than
                    # spawning a task each. Keeps the socket draining
                    # (these don't do heavy work) at one fewer task per
                    # event than the old create_task-everything path.
                    await self._dispatch_event(method, params)

    def _fire_and_forget(self, coro: Coroutine[Any, Any, None]) -> None:
        """Schedule *coro* as a tracked background task.

        Tasks are held in ``self._bg_tasks`` until done so they aren't
        garbage-collected mid-flight (a documented asyncio footgun), and
        so ``stop()`` can drain in-flight screencast decodes rather than
        cancelling them out from under the FrameBuffer writer.
        """
        task = asyncio.ensure_future(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _dispatch_event(self, method: str, params: dict[str, Any]) -> None:
        # Page.screencastFrame is handled directly in _recv_loop (it needs
        # its own task for the off-loop decode); everything here is a
        # cheap hook fire awaited inline by the recv loop.
        if method == "Page.navigatedWithinDocument" or method == "Page.frameNavigated":
            await self._hooks.fire("navigate", url=params.get("url", ""))
        elif method == "Page.loadEventFired":
            await self._hooks.fire("load")
        elif method == "Runtime.consoleAPICalled":
            args = [a.get("value", "") for a in params.get("args", [])]
            await self._hooks.fire("console", level=params.get("type", "log"), args=args)
        elif method == "Runtime.exceptionThrown":
            desc = params.get("exceptionDetails", {}).get("text", "")
            await self._hooks.fire("error", description=desc)
        elif method == "Page.javascriptDialogOpening":
            # Answered from a task: awaiting the reply here would block the
            # receive loop that delivers it.
            self._fire_and_forget(self._answer_dialog(params))

    async def _answer_dialog(self, params: dict[str, Any]) -> None:
        """Answer a JS dialog the way the Electron backend does, so no page
        ever waits for a person: alert/confirm/prompt are dismissed
        (confirm() is false, prompt() is null) and "leave this page?" is
        accepted, so navigate() is never blocked. Without an answer headless
        Chrome would freeze the page until one came."""
        kind = params.get("type", "")
        log.debug("answering %s dialog: %r", kind, params.get("message", ""))
        with suppress(Exception):
            await self._send(
                "Page.handleJavaScriptDialog", accept=kind in _ACCEPTED_DIALOGS
            )

    async def _on_screencast_frame(self, message: str | dict[str, Any], seq: int) -> None:
        """Decode one screencast frame and commit it to the FrameBuffer.

        `message` is the raw JSON of the event or its parsed `params`;
        `seq` is its arrival number.

        Ack ordering
        ------------
        `Page.screencastFrameAck` is Chrome's flow control: it sends at
        most `maxFramesInFlight` frames (default 3) before it gets an ack.
        With `ack_after_write=True` (the default) a frame is acked only
        after it was written, so at most that many are being decoded at
        once. They finish in any order; one that finishes after a newer
        frame was written is dropped (`stale_frames_dropped`), so the
        buffer never goes back in time. `ack_after_write=False` acks on
        arrival instead (no bound on decodes in flight).
        """
        width, height = self.capture_size
        loop = asyncio.get_running_loop()
        legacy_params = message if isinstance(message, dict) else None
        if not self._ack_after_write and legacy_params is not None:
            await self._send_nowait(
                "Page.screencastFrameAck", sessionId=legacy_params.get("sessionId", 0)
            )

        params: dict[str, Any] | None = legacy_params
        rgba = None
        fid = None
        try:
            params, rgba, error = await loop.run_in_executor(
                None, parse_and_decode, message, width, height
            )
            if error is not None or rgba is None:
                raise error or RuntimeError("decoder returned no image")
            fid = self._commit(rgba, seq)
            if fid is None:
                rgba = None
        except Exception:
            log.exception("screencast frame dropped")
        finally:
            if self._ack_after_write and params is not None:
                # In `finally` so a decode/write failure does not stall the
                # stream with an ack outstanding.
                await self._paced_ack(params.get("sessionId", 0))

        if rgba is None or fid is None or params is None:
            return
        ts = params.get("metadata", {}).get("timestamp", time.monotonic())
        frame = Frame(data=rgba, width=width, height=height, frame_id=fid, timestamp=ts)
        await self._hooks.fire("frame", frame=frame)

    def _commit(self, rgba: Any, seq: int) -> int | None:
        """Write a decoded frame unless a newer one was written already."""
        if seq < self._last_written_seq:
            self._stale_dropped += 1
            return None
        fid = self._buf.write(rgba)
        self._last_written_seq = seq
        return fid

    def _on_electron_announce(self, ring: int, slot: int, w: int, h: int) -> None:
        """A frame is ready in the Electron ring (called on the loop, in order)."""
        self._frame_seq += 1
        self._fire_and_forget(self._on_electron_frame(ring, slot, w, h, self._frame_seq))

    async def _on_electron_frame(self, ring: int, slot: int, w: int, h: int, seq: int) -> None:
        """Copy one frame out of the ring, convert it, commit it."""
        channel = self._electron
        if channel is None:
            return
        width, height = self.capture_size

        def convert() -> Any:
            view = channel.view(ring, slot, w, h)
            if view is None:
                return None
            rgba = bgra_premultiplied_to_rgba(view)
            del view
            if rgba.shape[:2] != (height, width):
                rgba = resize_rgba(rgba, width, height)
            return rgba

        rgba = None
        try:
            rgba = await asyncio.get_running_loop().run_in_executor(None, convert)
        except Exception:
            log.exception("electron frame dropped")
        finally:
            channel.free(ring, slot)
        if rgba is None:
            return
        fid = self._commit(rgba, seq)
        if fid is None:
            return
        frame = Frame(data=rgba, width=width, height=height, frame_id=fid,
                      timestamp=time.monotonic())
        await self._hooks.fire("frame", frame=frame)

    async def _paced_ack(self, session_id: Any) -> None:
        """Acknowledge a frame, no sooner than the fps cap allows.

        Each ack reserves the next slot (`_next_ack_at`) before sleeping,
        so frames finishing together are spaced out rather than all
        computing the same delay and acking at once — which is what let
        several frames in flight exceed `screencast_max_fps`.
        """
        interval = self._min_screencast_interval
        if interval:
            now = time.monotonic()
            slot = max(now, self._next_ack_at)
            self._next_ack_at = slot + interval
            if slot > now:
                await asyncio.sleep(slot - now)
        with suppress(Exception):
            await self._send_nowait("Page.screencastFrameAck", sessionId=session_id)

    # ------------------------------------------------------------------
    # Navigation & page control
    # ------------------------------------------------------------------

    async def navigate(self, url: str) -> None:
        """Navigate to *url* and wait for the page to stop loading."""
        await self._send("Page.navigate", url=url)

    async def reload(self, *, ignore_cache: bool = False) -> None:
        await self._send("Page.reload", ignoreCache=ignore_cache)

    async def eval(self, expression: str, *, await_promise: bool = False) -> Any:
        """Evaluate *expression* in the page context and return the result."""
        result = await self._send(
            "Runtime.evaluate",
            expression=expression,
            awaitPromise=await_promise,
            returnByValue=True,
        )
        return result.get("result", {}).get("value")

    async def wait_for_selector(self, selector: str, *, timeout: float = 10.0) -> bool:
        js = f"""
        new Promise((resolve) => {{
            const sel = {selector!r};
            if (document.querySelector(sel)) return resolve(true);
            const obs = new MutationObserver(() => {{
                if (document.querySelector(sel)) {{
                    obs.disconnect();
                    resolve(true);
                }}
            }});
            obs.observe(document.body, {{ childList: true, subtree: true }});
            setTimeout(() => {{ obs.disconnect(); resolve(false); }}, {int(timeout * 1000)});
        }})
        """
        return bool(await self.eval(js, await_promise=True))

    async def set_viewport(self, width: int, height: int) -> None:
        """Change the emulated viewport and re-point the screencast at it.

        The FrameBuffer is fixed-size, so a viewport that no longer
        matches it makes every subsequent `_buf.write()` raise inside a
        background task. That is warned about here rather than
        discovered as a stream that silently stopped.
        """
        self._width = width
        self._height = height
        self._warn_if_buffer_mismatch()
        if self._electron is not None:
            self._electron.resize(*self.capture_size, self._capture_scale)
            return
        await self._send(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=1,
            mobile=False,
        )
        if self._running:
            # maxWidth/maxHeight were baked in at startScreencast time.
            await self._restart_screencast()

    # ------------------------------------------------------------------
    # Extra HTTP headers
    # ------------------------------------------------------------------
    #
    # CDP's Network.setExtraHTTPHeaders replaces the *entire* header set
    # on every call — there is no incremental add/remove at the protocol
    # level. To expose an add/remove API anyway, headers are tracked
    # locally as named groups (one id -> one dict of headers, added
    # together and removed together) and the full merged dict is
    # recomputed and re-sent to CDP on every mutation.
    #
    # Merge order is insertion order of the groups; if two groups define
    # the same header name, the most-recently-added group wins.

    async def _push_headers(self) -> None:
        merged: dict[str, str] = {}
        for group in self._header_groups.values():
            merged.update(group)
        await self._send("Network.setExtraHTTPHeaders", headers=merged)

    async def header_add(self, headers: dict[str, str]) -> str:
        """
        Register a group of one or more extra HTTP headers and push the
        merged header set to Chrome via CDP.

        Returns an opaque ``id``. Pass it to ``header_remove`` later to
        remove exactly this group (other groups are unaffected).

        Example
        -------
        >>> gid = await bridge.header_add({"X-Trace-Id": "abc123"})
        >>> await bridge.header_remove(gid)
        """
        group_id = uuid.uuid4().hex
        self._header_groups[group_id] = dict(headers)
        await self._push_headers()
        return group_id

    async def header_remove(self, group_id: str) -> None:
        """Remove a header group by the id returned from ``header_add``,
        and push the updated header set to Chrome. No-op (does not raise)
        if the id is unknown."""
        self._header_groups.pop(group_id, None)
        await self._push_headers()

    async def header_remove_all(self) -> None:
        """Clear all extra headers and push the (now empty) set to Chrome."""
        self._header_groups.clear()
        await self._push_headers()

    def headers_current(self) -> dict[str, str]:
        """Return the currently merged header dict (local state, no CDP call)."""
        merged: dict[str, str] = {}
        for group in self._header_groups.values():
            merged.update(group)
        return merged

    # ------------------------------------------------------------------
    # Input (all raise if enable_input=False)
    # ------------------------------------------------------------------

    def _require_input(self) -> None:
        if not self._input_enabled:
            raise RuntimeError("Input is disabled (enable_input=False)")

    async def click(self, x: float, y: float, *, button: str = "left") -> None:
        self._require_input()
        for kind in ("mousePressed", "mouseReleased"):
            await self._send(
                "Input.dispatchMouseEvent",
                type=kind,
                x=x,
                y=y,
                button=button,
                clickCount=1,
            )

    async def click_element(
        self,
        selector: str | None = None,
        *,
        text: str | None = None,
        nth: int = 0,
        scroll_into_view: bool = False,
        timeout: float = 5.0,
        poll_interval: float = 0.15,
        button: str = "left",
    ) -> bool:
        """
        Click an element identified by *selector* and/or *text*, instead
        of a hardcoded pixel position.

        Resolution order, parameters, and return semantics for *finding*
        the element are identical to :meth:`get_bounds` — both methods
        share one implementation (``_build_finder_js``), so "what would
        click_element click?" and "what does get_bounds report?" never
        disagree. See :meth:`get_bounds` for the full resolution-order
        docs (selector first, text-substring-with-nearest-clickable-
        ancestor fallback second). This docstring only covers what's
        click-specific.

        Coordinates
        -----------
        The resolved element's ``getBoundingClientRect()`` center is used
        as the click point, passed straight to ``self.click()`` — same
        Input.dispatchMouseEvent path as a manual hardcoded-coordinate
        click.

        Parameters
        ----------
        selector:
            CSS selector, tried first.
        text:
            Substring to match against element text content; fallback if
            *selector* is None or matches nothing.
        nth:
            Index into the match list if more than one element matches
            (default: first match, 0).
        scroll_into_view:
            If True, calls ``element.scrollIntoView()`` and re-reads the
            bounding box before clicking. Default False, per your call —
            this does not scroll unless asked, since scrolling can shift
            unrelated layout and cause a different mis-click.
        timeout, poll_interval:
            Same semantics as ``wait_for_selector`` — poll until the
            element appears or *timeout* elapses.
        button:
            Forwarded to ``self.click()``.

        Returns
        -------
        bool
            True if an element was found and clicked, False on timeout.

        Raises
        ------
        RuntimeError
            If input is disabled — raised by the underlying ``click()``
            call's ``self._require_input()`` check.
        ValueError
            If neither *selector* nor *text* is given.
        """
        if selector is None and text is None:
            raise ValueError("click_element requires at least one of selector or text")

        box = await self.get_bounds(
            selector,
            text=text,
            nth=nth,
            scroll_into_view=scroll_into_view,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        if box is None:
            return False

        cx = box["x"] + box["width"] / 2
        cy = box["y"] + box["height"] / 2
        await self.click(cx, cy, button=button)
        return True

    # ------------------------------------------------------------------
    # Element bounds (no click)
    # ------------------------------------------------------------------
    #
    # get_bounds() is one real implementation with two @overload stubs
    # layered on top, so a type checker can narrow the return type from
    # *which literal value of nth was passed* instead of seeing one big
    # `dict | list[dict] | None` union on every call site. Without this,
    # `box = await br.get_bounds(sel)` followed by `box["x"]` makes a
    # type checker consider the `list[dict]` branch of the union too —
    # `list.__getitem__` only accepts int/slice, so `box["x"]` looks like
    # an error there even though, at the default `nth=0`, the *runtime*
    # return is always a single dict (or None). The two stubs below tell
    # the checker that an int (or the implicit default) `nth` means "you
    # get a dict or None back" and `nth=None` means "you get a list
    # back" — matching the actual runtime contract documented on the
    # implementation itself.
    #
    # These overloads are type-checking-only — they're never called at
    # runtime (the `...` bodies are never executed); only the final,
    # non-decorated `get_bounds` below has a real body.

    @overload
    async def get_bounds(
        self,
        selector: str | None = None,
        *,
        text: str | None = None,
        nth: int = 0,
        detail: bool = False,
        scroll_into_view: bool = False,
        timeout: float = 5.0,
        poll_interval: float = 0.15,
    ) -> dict[str, Any] | None: ...

    @overload
    async def get_bounds(
        self,
        selector: str | None = None,
        *,
        text: str | None = None,
        nth: None,
        detail: bool = False,
        scroll_into_view: bool = False,
        timeout: float = 5.0,
        poll_interval: float = 0.15,
    ) -> list[dict[str, Any]]: ...

    async def get_bounds(
        self,
        selector: str | None = None,
        *,
        text: str | None = None,
        nth: int | None = 0,
        detail: bool = False,
        scroll_into_view: bool = False,
        timeout: float = 5.0,
        poll_interval: float = 0.15,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """
        Resolve element(s) by *selector* and/or *text* and return their
        bounding box(es), without clicking anything.

        Resolution order
        -----------------
        1. If *selector* is given, ``document.querySelectorAll(selector)``
           is evaluated. If it yields at least one match, those matches
           are used directly (selector matches are NOT redirected to a
           clickable ancestor — if you wrote the selector, you meant
           that element).
        2. Otherwise — or if *selector* matched nothing — *text* is used
           as a case-insensitive substring match against every element's
           *own* text content (direct text-node children only, not
           descendants' concatenated text). Each match is then resolved
           to its nearest clickable ancestor (``a``, ``button``,
           ``input``, ``select``, ``textarea``, ``[role="button"]``,
           ``[onclick]``, ``summary``, ``label``, or the matched element
           itself if it's already one of those) and the result list is
           de-duplicated. This is the exact same resolution
           ``click_element`` uses (both methods share one
           implementation, ``_build_finder_js``), so "what would
           click_element click?" and "what does get_bounds report?"
           never disagree.
        3. Elements with a zero-area box (detached/hidden) are excluded
           from the result entirely — they never appear in the list and
           never count toward *nth*.

        This call polls (same as ``wait_for_selector``/``click_element``)
        until at least one element resolves or *timeout* elapses; it does
        not fail just because the page hasn't finished rendering yet.

        Parameters
        ----------
        selector:
            CSS selector, tried first.
        text:
            Substring to match against element text content; fallback if
            *selector* is None or matches nothing.
        nth:
            - ``int`` (default ``0``): return a single box — the box at
              that index in the match list, or ``None`` if there are
              fewer than ``nth + 1`` matches (or zero matches at all).
            - ``None``: return *every* matching box as a list (``[]`` if
              nothing matched). Useful when you don't know in advance
              how many elements a selector/text will match — e.g.
              collecting every row in a table or every link in a nav.
        detail:
            If True, each returned dict also includes ``tag`` (lowercased
            tag name) and ``text`` (a trimmed, truncated-to-200-chars
            snippet of the element's own visible text), in addition to
            ``x``/``y``/``width``/``height``. Default False — the plain
            geometry dict, which is all ``click_element`` itself needs
            internally.
        scroll_into_view:
            If True, scrolls the *nth* match into view and re-measures
            every box against the post-scroll layout before returning.
            Only meaningful when *nth* is an int — scrolling "the nth
            element" has no defined meaning when you've asked for the
            whole list. Combining ``scroll_into_view=True`` with
            ``nth=None`` raises ``ValueError`` rather than silently
            ignoring the flag, since silently dropping a parameter the
            caller explicitly set is exactly the kind of thing that
            bites someone later in a debugging session.
        timeout, poll_interval:
            Same semantics as ``wait_for_selector``/``click_element`` —
            poll until at least one element appears or *timeout*
            elapses.

        Returns
        -------
        dict | None
            When *nth* is an int: ``{"x", "y", "width", "height"}``
            (plus ``"tag"``/``"text"`` if *detail* is True), or ``None``
            if no element at that index was found within *timeout*.
        list[dict]
            When *nth* is ``None``: every matching box, in the order
            described above. Empty list if nothing matched within
            *timeout* — note this is a plain empty list, not ``None``,
            since "the list of matches" and "no list at all" are
            different things when *nth* itself wasn't asking for one
            specific element.

        Raises
        ------
        ValueError
            If neither *selector* nor *text* is given, or if
            ``scroll_into_view=True`` is combined with ``nth=None``.

        Examples
        --------
        Single element, the common case (mirrors what ``click_element``
        would click)::

            box = await br.get_bounds("#submit-button")
            if box is not None:
                print(box["x"], box["y"])

        Every row in a table, to drive your own iteration::

            rows = await br.get_bounds("table.results tr")
            for row in rows:
                cx = row["x"] + row["width"] / 2
                cy = row["y"] + row["height"] / 2
                await br.click(cx, cy)

        With detail, to disambiguate which text match you got::

            box = await br.get_bounds(text="Submit", detail=True)
            print(box["tag"], box["text"])
        """
        if selector is None and text is None:
            raise ValueError("get_bounds requires at least one of selector or text")
        if scroll_into_view and nth is None:
            raise ValueError(
                "scroll_into_view=True has no defined meaning with nth=None "
                "(there is no single element to scroll to) — pass an int nth, "
                "or drop scroll_into_view."
            )

        scroll_idx = nth if scroll_into_view else None
        finder_js = _build_finder_js(selector, text, scroll_into_view_nth=scroll_idx, detail=detail)

        elapsed = 0.0
        while True:
            boxes: list[dict[str, Any]] = await self.eval(finder_js, await_promise=False)
            if boxes:  # non-empty list — at least one element resolved
                break
            if elapsed >= timeout:
                boxes = []
                break
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

        if nth is None:
            return boxes
        if 0 <= nth < len(boxes):
            return boxes[nth]
        return None

    async def move(self, x: float, y: float) -> None:
        self._require_input()
        await self._send("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)

    async def scroll(self, x: float, y: float, delta_x: float = 0, delta_y: float = 100) -> None:
        self._require_input()
        await self._send(
            "Input.dispatchMouseEvent",
            type="mouseWheel",
            x=x,
            y=y,
            deltaX=delta_x,
            deltaY=delta_y,
        )

    async def key(
        self,
        key: str,
        *,
        kind: str = "keyDown",
        text: str | None = None,
    ) -> None:
        """
        Dispatch a key event. *key* is a DOM key value (e.g. 'Enter', 'a').
        NOTICE: This function is a bit wonkey and doesnt always work correctly, or as Expected!!

        *text* is the character CDP should report as generated by this
        keypress — required for Chrome to actually insert a character into
        a focused editable field. If omitted, defaults to *key* itself when
        *key* is a single printable character, and to "" otherwise (e.g.
        for 'Enter', 'Tab', 'Backspace', which shouldn't insert text).
        """
        self._require_input()
        if text is None:
            text = key if len(key) == 1 else ""
        await self._send(
            "Input.dispatchKeyEvent",
            type=kind,
            key=key,
            text=text if kind == "keyDown" else "",  # keyUp shouldn't carry text
        )

    async def type(self, text: str) -> None:
        """Insert *text* as if typed by the user."""
        self._require_input()
        await self._send("Input.insertText", text=text)

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------

    @property
    def buffer(self) -> FrameBuffer:
        return self._buf

    @property
    def capture_size(self) -> tuple[int, int]:
        """Size of the frames written to the buffer: viewport x capture_scale."""
        return self.capture_size_for(self._width, self._height, self._capture_scale)

    @staticmethod
    def capture_size_for(width: int, height: int, capture_scale: float) -> tuple[int, int]:
        """Frame size for a viewport and capture_scale, e.g. to size a FrameBuffer
        before the bridge exists."""
        return max(1, round(width * capture_scale)), max(1, round(height * capture_scale))

    def _warn_if_buffer_mismatch(self) -> None:
        """A FrameBuffer that does not match the frames costs a resize per frame."""
        cw, ch = self.capture_size
        bw = getattr(self._buf, "width", cw)
        bh = getattr(self._buf, "height", ch)
        if (bw, bh) != (cw, ch):
            log.warning(
                "frames are %dx%d (viewport %dx%d, capture_scale %g) but the "
                "FrameBuffer is %dx%d; every frame will be resampled on decode, "
                "which is slow. Size the buffer to bridge.capture_size.",
                cw, ch, self._width, self._height, self._capture_scale, bw, bh,
            )

    @property
    def browser_pid(self) -> int | None:
        """PID of the Chrome process, or None before start()."""
        return self._proc.pid if self._proc is not None else None

    @property
    def gpu_renderer(self) -> str | None:
        """The hardware renderer Chrome uses, or None when it renders in software."""
        return self._gpu_renderer

    @property
    def stale_frames_dropped(self) -> int:
        """Frames decoded after a newer one was written, and therefore discarded."""
        return self._stale_dropped

    async def frames(self) -> AsyncIterator[Frame]:
        """Async iterator of frames as they arrive from the screencast."""
        async for frame in self._buf:
            yield frame

    # ------------------------------------------------------------------
    # Event hooks
    # ------------------------------------------------------------------

    def on(self, event: str, cb: EventCallback) -> None:
        """
        Register *cb* for *event*.

        Supported events: ``"frame"``, ``"navigate"``, ``"load"``,
        ``"console"``, ``"error"``.

        *cb* may be a plain function or a coroutine function; both work.
        """
        self._hooks.register(event, cb)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


#: Decode moved to wbb/codec.py (it now dispatches on the payload's magic
#: bytes, because the screencast format is per-bridge). Re-exported so
#: anything importing wbb.browser._jpeg_to_rgba keeps working.
_jpeg_to_rgba = decode_frame


# Elements considered "clickable" when resolving a text match to its
# nearest interactive ancestor. Selector matches skip this entirely.
_CLICKABLE_SEL = 'a,button,input,select,textarea,[role="button"],[onclick],summary,label'


def _build_finder_js(
    selector: str | None,
    text: str | None,
    *,
    scroll_into_view_nth: int | None = None,
    detail: bool = False,
) -> str:
    """
    Build a JS expression for Runtime.evaluate that resolves elements by
    selector (preferred) or text substring (fallback) and returns a JSON
    array of every match's bounding box, in document order after the
    selector/text/nearest-clickable-ancestor resolution described below.
    Returns ``[]`` (not ``null``) if nothing resolves — callers handle
    the "empty vs missing index" distinction on the Python side
    (``get_bounds``/``click_element``), since whether an empty list means
    "still loading, keep polling" or "definitely absent" depends on
    elapsed time the JS itself has no visibility into.

    This single function is shared by both ``click_element`` and
    ``get_bounds`` — there is exactly one implementation of the
    selector/text resolution logic, not one per caller, which is what
    guarantees they never disagree about which element a given
    selector/text resolves to.

    Resolution order
    -----------------
    1. If *selector* is given, ``document.querySelectorAll(selector)`` is
       evaluated. If it yields at least one match, those matches are used
       directly (selector matches are NOT redirected to a clickable
       ancestor — if you wrote the selector, you meant that element).
    2. Otherwise — or if *selector* matched nothing — *text* is used as a
       case-insensitive substring match against every element's *own*
       text content (direct text-node children only, not descendants'
       concatenated text). Each match is then resolved to its nearest
       clickable ancestor (``a``, ``button``, ``input``, ``select``,
       ``textarea``, ``[role="button"]``, ``[onclick]``, ``summary``,
       ``label``, or the matched element itself if it's already one of
       those) and the result list is de-duplicated. This matters in
       practice: matching text like "Login" inside
       ``<button><b>Login</b></button>`` should resolve to the button,
       not the inert ``<b>`` wrapping it — verified against jsdom.

    Each returned box is ``{x, y, width, height}`` (viewport-relative —
    the coordinate space ``Input.dispatchMouseEvent`` expects), or, if
    *detail* is True, additionally ``{tag, text}`` where ``tag`` is the
    lowercased tag name and ``text`` is a trimmed, whitespace-collapsed,
    200-char-truncated snippet of the element's own text content (same
    "direct text-node children only" rule as the text-match step above).
    Elements with a zero-area box (detached or ``display: none``) are
    excluded from the output entirely — they never occupy a slot in the
    returned array, so they never shift or get assigned an *nth* index.

    *scroll_into_view_nth*, if given, calls ``element.scrollIntoView()``
    on exactly that index of the (deduplicated) match list before any
    boxes are measured, so every returned box — not just that one
    element's — reflects the post-scroll layout. Mirrors the original
    click_element behavior of re-reading the bounding box after a
    scroll, generalized to the fact that this function now always
    returns the full list rather than one pre-selected box.

    *selector* and *text* are JSON-encoded into the expression so
    arbitrary strings (quotes, backslashes, unicode) embed safely —
    ``json.dumps`` rather than Python ``repr``, since this is JS, not
    Python (the existing ``wait_for_selector`` uses ``repr`` because it
    calls ``querySelector`` directly with a Python-side f-string; this
    builds a bigger expression so a JSON literal is cleaner).
    """
    sel_json = json.dumps(selector) if selector is not None else "null"
    text_json = json.dumps(text) if text is not None else "null"
    detail_json = "true" if detail else "false"
    scroll_idx_json = str(int(scroll_into_view_nth)) if scroll_into_view_nth is not None else "null"

    return f"""
(() => {{
    const sel = {sel_json};
    const textNeedle = {text_json};
    const wantDetail = {detail_json};
    const scrollIdx = {scroll_idx_json};
    const CLICKABLE_SEL = {json.dumps(_CLICKABLE_SEL)};

    function nearestClickable(el) {{
        if (el.matches && el.matches(CLICKABLE_SEL)) return el;
        const anc = el.closest ? el.closest(CLICKABLE_SEL) : null;
        return anc || el;
    }}

    let matches = [];
    if (sel !== null) {{
        matches = Array.from(document.querySelectorAll(sel));
    }}
    if (matches.length === 0 && textNeedle !== null) {{
        const needle = textNeedle.toLowerCase();
        matches = Array.from(document.querySelectorAll('*')).filter(el => {{
            let own = '';
            for (const node of el.childNodes) {{
                if (node.nodeType === Node.TEXT_NODE) own += node.textContent;
            }}
            return own.toLowerCase().includes(needle);
        }});
        matches = matches.map(nearestClickable);
        matches = Array.from(new Set(matches));
    }}

    if (scrollIdx !== null && matches[scrollIdx]) {{
        matches[scrollIdx].scrollIntoView({{ block: 'center', inline: 'center' }});
    }}

    const out = [];
    for (const el of matches) {{
        const r = el.getBoundingClientRect();
        if (r.width === 0 && r.height === 0) continue;  // detached/hidden
        const box = {{ x: r.x, y: r.y, width: r.width, height: r.height }};
        if (wantDetail) {{
            box.tag = el.tagName ? el.tagName.toLowerCase() : '';
            let own = '';
            for (const node of el.childNodes) {{
                if (node.nodeType === Node.TEXT_NODE) own += node.textContent;
            }}
            own = own.trim().replace(/\\s+/g, ' ');
            box.text = own.length > 200 ? own.slice(0, 200) : own;
        }}
        out.push(box);
    }}
    return out;
}})()
"""
