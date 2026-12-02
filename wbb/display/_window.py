"""
_window.py — SDL2 window, renderer, and streaming texture for one
DisplayClient.

Why no second thread / no second main loop
--------------------------------------------
The GTK4 DisplayClient this replaces spent a large fraction of its
code (``_GtkThread``-equivalent setup, ``_gtk_ready``/``_gtk_stopped``
handshakes, ``GLib.idle_add`` for every frame and every input
callback, ``run_coroutine_threadsafe`` for the reverse direction)
managing the fact that GTK *owns* its own GLib main loop and that loop
must run on the thread that created the window. SDL2 has no such
ownership claim — ``SDL_PollEvent``/``SDL_RenderPresent`` are just
function calls, not a competing event loop. So the entire frame
pump + input loop here runs as a single coroutine on the caller's own
asyncio loop, alternating between "drain pending SDL events"
(non-blocking, ``SDL_PollEvent`` returns 0 immediately once the queue
is empty) and "wait for the next frame from the FrameBuffer" — no
thread handoff, no cross-thread Event/Future plumbing anywhere in this
file. This is the main structural win promised in the design
discussion, not just a smaller diff.

Pixel format
------------
``SDL_PIXELFORMAT_ABGR8888`` is SDL2's name for what numpy gives you
when you read an H×W×4 uint8 array as one little-endian uint32 per
pixel: byte order R,G,B,A in memory becomes, read as a single
little-endian uint32, 0xAABBGGRR — which is exactly the channel
ordering SDL calls ABGR8888. No channel-swizzling step is needed
between wbb's RGBA numpy convention and this texture format, unlike
the old code's BGR->RGBA swap in browser.py's turbojpeg path (that one
is for a different reason — turbojpeg decodes to BGR — and is
unrelated to this).

Multi-monitor coordinates — read this before debugging a position bug
------------------------------------------------------------------------
Both placement backends (KWin's ``frameGeometry``/``geometry``, X11's
``XMoveWindow``/EWMH) operate on a **single global virtual-desktop
coordinate space** that spans every monitor — this is how X11/Xinerama
and KWin's own internal model both work; there is no per-monitor-local
origin at that layer. A monitor placed to the left of and slightly
above your primary monitor sits at, e.g., x<0 and a *negative* y
offset (its top-left corner is above the primary's top-left corner) —
not at (0, 0) the way you'd expect if each monitor had its own
separate coordinate origin.

``list_displays()``/``display_bounds()`` below expose
``SDL_GetDisplayBounds``, which reports each display's bounding
rectangle already converted into that same global space SDL itself
uses — so a position computed as ``(primary_bounds.x + local_x,
primary_bounds.y + local_y)`` lands correctly regardless of which
monitor is "first" in enumeration order or how the monitors are
physically arranged relative to each other. ``DisplayClient`` exposes
this as ``resolve_position(monitor_index, local_x, local_y)`` — see
client.py — rather than asking callers to call SDL functions directly.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import sdl2
from sdl2 import syswm

from .. import _compat
from . import _win32
from . import alpha as _alpha
from .geometry import scaled_size
from .placement import NativeHandle
from .window_type import WindowType, apply_gamescope_overlay, apply_window_type, needs_pre_map

log = logging.getLogger(__name__)

_SDL_INITIALIZED = False


def _ensure_sdl_init() -> None:
    global _SDL_INITIALIZED
    if _SDL_INITIALIZED:
        return
    if sys.platform == "win32":
        # Must precede SDL_Init: DPI awareness is process-wide and can
        # only be set once, before the first window. Without it Windows
        # virtualises coordinates on scaled monitors (125 %, 150 % ...),
        # so positions, display bounds and window sizes all come out in
        # scaled units, placement lands off by the scale factor, and a
        # layered alpha window gets bitmap-stretched (blurry). Set at
        # normal priority, so an SDL_WINDOWS_DPI_AWARENESS environment
        # variable still overrides it. Needs SDL >= 2.24; older builds
        # ignore the unknown hint.
        sdl2.SDL_SetHint(b"SDL_WINDOWS_DPI_AWARENESS", b"permonitorv2")
    video_was_up = bool(sdl2.SDL_WasInit(sdl2.SDL_INIT_VIDEO))
    if sdl2.SDL_Init(sdl2.SDL_INIT_VIDEO) != 0:
        raise RuntimeError(f"SDL_Init failed: {sdl2.SDL_GetError().decode(errors='replace')}")
    if not video_was_up:
        # Only when this call started video: if something else did, the
        # visual it used is unknown.
        _alpha.note_video_init()
    _SDL_INITIALIZED = True


@dataclass
class MouseState:
    """
    Tiny local replacement for GTK4's per-gesture button tracking. SDL2
    reports mouse buttons as a bitmask on motion events but as a
    discrete button number on press/release — this just normalizes
    "which button" into the same int convention the old GTK4
    DisplayClient used (1=left, 2=middle, 3=right), matching
    Gdk.BUTTON_PRIMARY/MIDDLE/SECONDARY numbering so existing
    on_mouse_event callbacks (like main.py's mC()) don't need to
    change.
    """

    last_x: float = 0.0
    last_y: float = 0.0


_SDL_BUTTON_MAP = {
    sdl2.SDL_BUTTON_LEFT: 1,
    sdl2.SDL_BUTTON_MIDDLE: 2,
    sdl2.SDL_BUTTON_RIGHT: 3,
}


@dataclass(frozen=True)
class DisplayBounds:
    """One monitor's bounding rectangle in SDL's global virtual-desktop
    coordinate space — see this module's "Multi-monitor coordinates"
    docstring section for why that space, not a per-monitor-local
    origin, is what every placement backend actually expects."""

    index: int
    x: int
    y: int
    width: int
    height: int


#: Windows created by this process and not yet closed. Only used to
#: decide whether SDL's video subsystem can safely be bounced to pick up
#: a forced ARGB visual (see alpha.prepare). Holds the objects, not their
#: id(): a window dropped without close() still owns a live SDL window,
#: so it must keep counting, and its id() must not be reused by a new one.
_LIVE_WINDOWS: set[SDLWindow] = set()


def _live_windows() -> int:
    return len(_LIVE_WINDOWS)


def preinit_alpha(display_name: str | None = None) -> bool:
    """Force an ARGB visual for windows created later in this process.

    Call this before anything else touches SDL if you intend to create an
    `alpha=True` window *after* something that initialises SDL video —
    `list_displays()` and `centered_position()` both do. Returns True if
    a 32-bit visual was found and the hint was set.

    Not needed when the alpha window is the first SDL window in the
    process; `SDLWindow` handles that case itself.
    """
    prep = _alpha.prepare(True, display_name=display_name, live_windows=_live_windows())
    return prep.x11_visual_id is not None


def centered_position(
    width: int,
    height: int,
    monitor: int = 0,
) -> tuple[int, int]:
    """Monitor-relative top-left that centres a `width` x `height` window.

    Positions in wbb are relative to a monitor, so the return value is
    meant to be passed straight to `DisplayClient(position=...,
    monitor=...)`. Hard-coding an absolute position is what breaks on a
    multi-monitor setup with mixed resolutions: (40, 40) is fine on the
    monitor you developed on and off-screen on the next one.

    Falls back to (0, 0) if the monitor cannot be measured.
    """
    try:
        displays = list_displays()
    except Exception:
        return (0, 0)
    if not displays:
        return (0, 0)
    d = displays[monitor] if 0 <= monitor < len(displays) else displays[0]
    return (max(0, (d.width - width) // 2), max(0, (d.height - height) // 2))


def video_driver() -> str:
    """Which video driver SDL2 selected — "x11", "wayland", "windows"...

    Worth checking before debugging anything placement-related: on a
    Plasma Wayland session SDL2 may pick either `x11` (an XWayland
    window, where EWMH and the SHAPE extension are available) or
    `wayland` (a native surface, where neither is and the compositor
    owns positioning entirely). The two behave nothing alike and there
    is no way to tell them apart from the session type alone.

    Initialises SDL video if it is not up yet. Returns "" if SDL cannot
    report one.
    """
    _ensure_sdl_init()
    name = sdl2.SDL_GetCurrentVideoDriver()
    return name.decode(errors="replace") if name else ""


def list_displays() -> list[DisplayBounds]:
    """
    Enumerate every monitor's global bounding rectangle via
    ``SDL_GetNumVideoDisplays``/``SDL_GetDisplayBounds``.

    Safe to call before any window exists — display enumeration in
    SDL2 does not require a window, only ``SDL_Init(SDL_INIT_VIDEO)``
    to have run (``_ensure_sdl_init()`` below).

    Enumeration order matches whatever the OS/compositor reports
    (commonly, but not guaranteed to be, left-to-right physical
    order) — same caveat the old GTK4 client's ``monitor=`` parameter
    docstring already called out for ``Gdk.Display.get_monitors()``.
    Match by inspecting ``.x``/``.y`` against what you know about your
    own physical layout, not by assuming index 0 is "the left one".
    """
    _ensure_sdl_init()
    out: list[DisplayBounds] = []
    n = sdl2.SDL_GetNumVideoDisplays()
    rect = sdl2.SDL_Rect()
    for i in range(n):
        if sdl2.SDL_GetDisplayBounds(i, ctypes.byref(rect)) == 0:
            out.append(DisplayBounds(index=i, x=rect.x, y=rect.y, width=rect.w, height=rect.h))
        else:
            log.warning(
                "SDL_GetDisplayBounds failed for display %d: %s",
                i,
                sdl2.SDL_GetError().decode(errors="replace"),
            )
    return out


class SDLWindow:
    """
    Owns one SDL2 window + accelerated renderer + one streaming
    texture that gets re-uploaded every frame.

    Must be constructed and used entirely from the thread that will
    also call ``poll_events``/``push_frame`` — in this codebase that's
    always the single asyncio task DisplayClient.run_async() drives
    (see client.py). SDL2 itself has no thread-affinity requirement as
    strict as GTK4's, but mixing SDL calls across threads without your
    own locking is still unsupported by SDL2's own docs, so this class
    doesn't attempt it.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        title: str,
        wm_class: str,
        borderless: bool,
        resizable: bool = False,
        window_type: WindowType = WindowType.NORMAL,
        alpha: bool = False,
        gamescope_overlay: bool = False,
        x11_display_name: str | None = None,
        position: tuple[int, int] | None = None,
        vsync: bool = False,
        scale: float = 1.0,
    ) -> None:
        # close() runs on a half-built window if construction fails, so
        # every resource it releases exists from the start.
        self.window = None
        self.renderer = None
        # SDL_RENDERER_PRESENTVSYNC makes SDL_RenderPresent wait for the
        # vblank: measured 8-10 ms on a 60 Hz monitor, spent blocking the
        # asyncio loop this window runs on. A compositor already syncs
        # windows to the screen, so it is off unless asked for.
        self._present_flags = sdl2.SDL_RENDERER_PRESENTVSYNC if vsync else 0
        # Window size = frame size x scale; the GPU stretches the texture.
        self._scale = scale
        self._layered: _win32.LayeredPresenter | None = None
        self._texture: ctypes.c_void_p | None = None

        # MUST run before _ensure_sdl_init(). SDL2's X11 backend resolves
        # the screen's visual once, in X11_VideoInit — i.e. inside
        # SDL_Init(SDL_INIT_VIDEO) — not per window. A
        # SDL_VIDEO_X11_VISUALID set after SDL_Init is simply never read,
        # which is why alpha=True previously reported "found visual 0x95
        # (depth 32)" and then produced a 24-bit window anyway.
        self._alpha_prep = _alpha.prepare(
            alpha, display_name=x11_display_name, live_windows=_live_windows()
        )
        _ensure_sdl_init()

        # SDL_HINT_APP_NAME / the X11 WM_CLASS hint must be set BEFORE
        # SDL_CreateWindow — this is what the KWin/X11 placement
        # backends match against (see placement/kwin.py,
        # placement/x11_ewmh.py), so it has to be stable and set early,
        # not relabeled after the fact.
        #
        # X11 and Wayland use DIFFERENT SDL hints for the class/app-id,
        # and which one matters depends on the subsystem SDL2 selects at
        # runtime (x11 vs native wayland). Set BOTH so the window's
        # resourceClass / app-id is `wm_class` either way — otherwise, on
        # a native Wayland session, KWin's `resourceClass == wmClass`
        # match in the scripting backend finds nothing and positioning
        # silently no-ops even with pydbus installed.
        wmc = wm_class.encode()
        sdl2.SDL_SetHint(b"SDL_VIDEO_X11_WMCLASS", wmc)
        # SDL_VIDEO_WAYLAND_WMCLASS exists on newer SDL2; SDL_APP_ID is the
        # broader name. Set whichever the installed SDL exposes (both are
        # harmless no-ops if unrecognised by this SDL build).
        sdl2.SDL_SetHint(b"SDL_VIDEO_WAYLAND_WMCLASS", wmc)
        sdl2.SDL_SetHint(b"SDL_APP_ID", wmc)

        # Window type is read by the WM at map time, so a window that
        # needs a non-default type is created HIDDEN, gets the property,
        # and is only then shown — one real map, with the property
        # already in place. See window_type.py.
        self._pre_map = needs_pre_map(window_type) or gamescope_overlay
        flags = sdl2.SDL_WINDOW_HIDDEN if self._pre_map else sdl2.SDL_WINDOW_SHOWN

        # Windows per-pixel alpha goes through UpdateLayeredWindow, not
        # the SDL renderer; see _win32.py. The layered bitmap covers the
        # whole window rect, frame included, so a framed window would
        # lose its decorations and get mouse coordinates offset by the
        # frame. Force borderless rather than ship that.
        use_layered = alpha and sys.platform == "win32" and _win32.available()
        if use_layered and not borderless:
            log.info("alpha: forcing borderless on Windows (layered windows have no frame)")
            borderless = True

        if borderless:
            flags |= sdl2.SDL_WINDOW_BORDERLESS
        if resizable:
            flags |= sdl2.SDL_WINDOW_RESIZABLE

        self._wm_class = wm_class
        self._window_type = window_type
        self._x11_display_name = x11_display_name
        # Stored, not passed through, because _create_window_and_renderer
        # runs a second time on the alpha software-renderer retry below
        # and must recreate the window at the same place.
        self._position = position
        try:
            self._create_window_and_renderer(
                title, width, height, flags, alpha, with_renderer=not use_layered
            )

            handle = self.native_handle()
            self.alpha_active: bool = False
            if use_layered:
                self.alpha_active = self._init_layered(handle, alpha)
                if not self.alpha_active:
                    handle = self.native_handle()
            elif alpha:
                verified = _alpha.verify(handle, display_name=x11_display_name)
                # None => not determinable (native Wayland, or no python-xlib).
                # On Wayland the surface is ARGB anyway, so None is optimistic
                # rather than pessimistic; False is a hard "the window is 24-bit".
                self.alpha_active = verified is not False

                if not self.alpha_active:
                    # The accelerated renderer forces SDL_WINDOW_OPENGL, and
                    # X11_GL_GetVisual then picks its own GLX visual, which
                    # can override the one we forced. The software renderer
                    # composites through the window's own visual instead, so
                    # retry once with it before giving up. One extra window
                    # creation at startup; nothing per frame.
                    log.info(
                        "alpha: window is not 32-bit with the accelerated "
                        "renderer; retrying with the software renderer"
                    )
                    sdl2.SDL_DestroyRenderer(self.renderer)
                    sdl2.SDL_DestroyWindow(self.window)
                    # Cleared so the failure path's close() cannot destroy
                    # them a second time if the recreation below raises.
                    self.renderer = None
                    self.window = None
                    self._create_window_and_renderer(
                        title, width, height, flags, alpha, force_software=True
                    )
                    handle = self.native_handle()
                    self.alpha_active = (
                        _alpha.verify(handle, display_name=x11_display_name) is not False
                    )

                if not self.alpha_active:
                    log.warning(
                        "alpha=True requested but the window is not 32-bit (%s), "
                        "with either renderer. Frames will render opaque. Check "
                        "that a compositor is running and that python-xlib can "
                        "reach the display.",
                        self._alpha_prep.describe(),
                    )
                elif self._software_renderer:
                    log.info("alpha: active (software renderer)")

            self.window_type_active: bool = False
            if self._pre_map:
                self.window_type_active = apply_window_type(
                    handle, window_type, display_name=x11_display_name
                )
                if gamescope_overlay:
                    apply_gamescope_overlay(handle, True, display_name=x11_display_name)
                sdl2.SDL_ShowWindow(self.window)

            self._texture = None
            self._tex_size: tuple[int, int] = (0, 0)
            self._tex_capacity: tuple[int, int] = (0, 0)
            #: Sub-rectangle of the texture actually in use, or None when the
            #: frame fills it exactly.
            self._src_rect: sdl2.SDL_Rect | None = None
            # The rect currently locked by lock_frame(), or None.
            self._locked: sdl2.SDL_Rect | None = None
            self._mouse = MouseState()
        except BaseException:
            # Anything that raises after SDL_CreateWindow (renderer creation,
            # the alpha retry) would otherwise leak a live SDL window that
            # _LIVE_WINDOWS never saw, and a later alpha.prepare() would
            # restart SDL video underneath it.
            self.close()
            raise
        _LIVE_WINDOWS.add(self)

    def _init_layered(self, handle: NativeHandle, alpha: bool) -> bool:
        """Attach a LayeredPresenter; on failure, fall back to an opaque
        window with the normal SDL renderer. Returns alpha_active."""
        hwnd = handle.win32_hwnd
        if hwnd:
            try:
                self._layered = _win32.LayeredPresenter(hwnd)
                log.info("alpha: active (win32 UpdateLayeredWindow)")
                return True
            except Exception:
                log.exception("alpha: could not set up the layered window")
        else:
            log.warning("alpha: SDL did not report a Win32 window handle")

        log.warning("alpha=True requested but unavailable; frames will render opaque.")
        self.renderer = sdl2.SDL_CreateRenderer(
            self.window, -1, sdl2.SDL_RENDERER_ACCELERATED | self._present_flags
        ) or sdl2.SDL_CreateRenderer(self.window, -1, 0)
        if not self.renderer:
            raise RuntimeError(
                f"SDL_CreateRenderer failed: {sdl2.SDL_GetError().decode(errors='replace')}"
            )
        _alpha.configure_renderer(self.renderer, False)
        return False

    # ------------------------------------------------------------------
    # Native handle (for placement backends)
    # ------------------------------------------------------------------
    def native_handle(self) -> NativeHandle:
        info = syswm.SDL_SysWMinfo()
        sdl2.SDL_VERSION(info.version)
        if sdl2.SDL_GetWindowWMInfo(self.window, ctypes.byref(info)) != sdl2.SDL_TRUE:
            return NativeHandle(subsystem="unknown", window_title="", wm_class=self._wm_class)

        title = (sdl2.SDL_GetWindowTitle(self.window) or b"").decode(errors="replace")

        if info.subsystem == sdl2.SDL_SYSWM_WAYLAND:
            return NativeHandle(
                subsystem="wayland",
                window_title=title,
                wm_class=self._wm_class,
                wayland_display=int(info.info.wl.display or 0) or None,
                wayland_surface=int(info.info.wl.surface or 0) or None,
            )
        elif info.subsystem == sdl2.SDL_SYSWM_X11:
            return NativeHandle(
                subsystem="x11",
                window_title=title,
                wm_class=self._wm_class,
                x11_display=int(info.info.x11.display or 0) or None,
                x11_window=int(info.info.x11.window or 0) or None,
            )
        elif info.subsystem == sdl2.SDL_SYSWM_WINDOWS:
            return NativeHandle(
                subsystem="windows",
                window_title=title,
                wm_class=self._wm_class,
                win32_hwnd=int(info.info.win.window or 0) or None,
            )
        return NativeHandle(subsystem="unknown", window_title=title, wm_class=self._wm_class)

    def current_display_index(self) -> int:
        """Which monitor (index into list_displays()) this window is
        currently on, per SDL_GetWindowDisplayIndex. Returns 0 (assume
        primary) if SDL can't determine it — same defensive default
        list_displays()'s caller (client.py) already falls back to."""
        idx = sdl2.SDL_GetWindowDisplayIndex(self.window)
        return max(int(idx), 0)

    # ------------------------------------------------------------------
    # Frame upload
    # ------------------------------------------------------------------
    def _create_window_and_renderer(
        self,
        title: str,
        width: int,
        height: int,
        flags: int,
        alpha: bool,
        *,
        force_software: bool = False,
        with_renderer: bool = True,
    ) -> None:
        """Create the SDL window and its renderer. Idempotent per call.

        with_renderer=False creates the window only; used for the Win32
        layered alpha path, where a Direct3D swap chain on the same
        window would fight UpdateLayeredWindow.
        """
        self._software_renderer = force_software

        # A real position here, rather than SDL_WINDOWPOS_UNDEFINED, is
        # what stops the window manager applying its own placement
        # policy at map time. SDL2's X11 backend turns a concrete x/y
        # into a USPosition entry in WM_NORMAL_HINTS, the standard "the
        # user asked for exactly this spot" signal, and WMs skip
        # placement for windows carrying it. Without this the window is
        # born wherever the WM decides (KWin's placement policy is
        # configurable and "Centered" is one of the choices) and the
        # requested position only ever arrives afterwards, as a move
        # the WM is free to refuse.
        #
        # NOT independently verified that KWin honours USPosition for
        # every window type — notably notification/OSD types, which KWin
        # groups as "special windows". DisplayClient's placement-settle
        # readback reports what actually happened; see
        # client.py's _settle_placement().
        pos_x, pos_y = (
            self._position if self._position is not None
            else (sdl2.SDL_WINDOWPOS_UNDEFINED, sdl2.SDL_WINDOWPOS_UNDEFINED)
        )
        self.window = sdl2.SDL_CreateWindow(
            title.encode(),
            pos_x,
            pos_y,
            width,
            height,
            flags,
        )
        if not self.window:
            raise RuntimeError(
                f"SDL_CreateWindow failed: {sdl2.SDL_GetError().decode(errors='replace')}"
            )

        if not with_renderer:
            self.renderer = None
            return

        renderer_flags = (
            sdl2.SDL_RENDERER_SOFTWARE
            if force_software
            else sdl2.SDL_RENDERER_ACCELERATED | self._present_flags
        )
        if force_software:
            # SDL_RENDER_DRIVER is process-global and read on every
            # SDL_CreateRenderer, so it is set for this one call only.
            # Left set, every later window in the process, alpha or not,
            # silently got the software renderer.
            prev = sdl2.SDL_GetHint(b"SDL_RENDER_DRIVER")
            sdl2.SDL_SetHint(b"SDL_RENDER_DRIVER", b"software")
            try:
                self.renderer = sdl2.SDL_CreateRenderer(self.window, -1, renderer_flags)
            finally:
                # An empty value is SDL's "no preference"; a value that came
                # from the environment is put back as it was.
                sdl2.SDL_SetHint(b"SDL_RENDER_DRIVER", prev or b"")
        else:
            self.renderer = sdl2.SDL_CreateRenderer(self.window, -1, renderer_flags)
        if not self.renderer:
            # Accelerated+vsync isn't available everywhere (e.g. some
            # software/VM GL drivers) — fall back to whatever SDL can
            # give us rather than hard-failing the whole window.
            log.warning(
                "Renderer unavailable (%s); falling back to SDL's default "
                "renderer flags.",
                sdl2.SDL_GetError().decode(errors="replace"),
            )
            self.renderer = sdl2.SDL_CreateRenderer(self.window, -1, 0)
        if not self.renderer:
            raise RuntimeError(
                f"SDL_CreateRenderer failed: {sdl2.SDL_GetError().decode(errors='replace')}"
            )

        # Clear colour + its blend mode. With alpha on this writes alpha 0
        # instead of blending; with alpha off it clears to opaque black
        # rather than SDL's default draw colour.
        _alpha.configure_renderer(self.renderer, alpha)

    def _ensure_texture(self, w: int, h: int) -> bool:
        """Make the texture big enough for a w x h frame; resize the window.

        The texture is grow-only, and only the used sub-rectangle is
        uploaded and blitted. A window that resizes every frame used to
        destroy and recreate its texture every frame — a GPU allocation
        plus a driver round-trip per frame, which is what makes a
        continuously resizing window stutter. Now the texture is
        reallocated only when the frame grows past the largest size seen
        so far, which converges after a second or two.

        Returns whether the frame size changed.
        """
        cap_w, cap_h = self._tex_capacity
        if self._texture is None or w > cap_w or h > cap_h:
            if self._texture:
                sdl2.SDL_DestroyTexture(self._texture)
            cap_w, cap_h = max(w, cap_w), max(h, cap_h)
            self._texture = sdl2.SDL_CreateTexture(
                self.renderer,
                sdl2.SDL_PIXELFORMAT_ABGR8888,
                sdl2.SDL_TEXTUREACCESS_STREAMING,
                cap_w,
                cap_h,
            )
            if not self._texture:
                raise RuntimeError(
                    f"SDL_CreateTexture failed: {sdl2.SDL_GetError().decode(errors='replace')}"
                )
            _alpha.configure_texture(self._texture)
            if self._scale != 1.0:
                # Linear filtering when stretched; SDL's default is nearest.
                sdl2.SDL_SetTextureScaleMode(self._texture, sdl2.SDL_ScaleModeLinear)
            self._tex_capacity = (cap_w, cap_h)

        resized = (w, h) != self._tex_size
        if resized:
            self._tex_size = (w, h)
            sdl2.SDL_SetWindowSize(self.window, *self.scaled_size(w, h))
        return resized

    def scaled_size(self, w: int, h: int) -> tuple[int, int]:
        """Window size for a w x h frame."""
        return scaled_size(w, h, self._scale)

    def lock_frame(self, w: int, h: int) -> tuple[np.ndarray, bool] | None:
        """Lock the texture for a w x h frame and return its pixel memory.

        Returns `(view, resized)`: `view` is a writable h x w x 4 uint8
        array over the texture's own staging memory (rows may be padded
        to the texture pitch). Fill it — from any thread; it is plain
        memory until the unlock — then call `unlock_and_present()` on this
        window's thread. Writing the final pixels straight into the
        texture saves the full-frame copy `push_frame` makes, and lets
        that work run off the event loop.

        Returns None when this window cannot do this (the Win32 layered
        path) or the lock fails; use `push_frame` then.
        The view must not be touched after `unlock_and_present()`.
        """
        if self._layered is not None or self._locked is not None:
            return None
        resized = self._ensure_texture(w, h)
        rect = sdl2.SDL_Rect(0, 0, w, h)
        pixels_ptr = ctypes.c_void_p()
        pitch = ctypes.c_int()
        if sdl2.SDL_LockTexture(
            self._texture, rect, ctypes.byref(pixels_ptr), ctypes.byref(pitch)
        ) != 0 or not pixels_ptr.value:
            return None
        span = pitch.value * (h - 1) + w * 4
        raw = (ctypes.c_uint8 * span).from_address(pixels_ptr.value)
        view = np.lib.stride_tricks.as_strided(
            np.frombuffer(memoryview(raw).cast("B"), dtype=np.uint8),
            shape=(h, w, 4),
            strides=(pitch.value, 4, 1),
            writeable=True,
        )
        self._locked = rect
        return view, resized

    def unlock_and_present(self) -> None:
        """Upload the frame written into `lock_frame`'s view and present it."""
        rect = self._locked
        if rect is None:
            return
        self._locked = None
        sdl2.SDL_UnlockTexture(self._texture)
        full = (rect.w, rect.h) == self._tex_capacity
        self._src_rect = None if full else sdl2.SDL_Rect(0, 0, rect.w, rect.h)
        sdl2.SDL_RenderClear(self.renderer)
        sdl2.SDL_RenderCopy(self.renderer, self._texture, self._src_rect, None)
        sdl2.SDL_RenderPresent(self.renderer)

    def push_frame(self, arr: np.ndarray) -> bool:
        """
        Upload one H×W×4 uint8 RGBA frame and present it, on this thread.
        Re-creates the streaming texture if the frame grew (see
        ``_ensure_texture``). Returns whether the frame size changed.

        ``lock_frame``/``unlock_and_present`` do the same without the
        extra copy and let the copy run elsewhere; this is the simple
        path, and the only one on the Win32 layered window.
        """
        if self._layered is not None:
            # The swizzle into the DIB reads strided views, so no
            # contiguity copy is needed on this path.
            resized = self._layered.present(arr)
            if resized:
                self._tex_size = self._layered.size
            return resized

        h, w = int(arr.shape[0]), int(arr.shape[1])
        locked = self.lock_frame(w, h)
        if locked is None:
            # Lock failed (driver quirk): upload through SDL instead of
            # dropping the frame.
            resized = self._ensure_texture(w, h)
            if arr.dtype != np.uint8 or not arr.flags["C_CONTIGUOUS"]:
                arr = np.ascontiguousarray(arr, dtype=np.uint8)
            rect = sdl2.SDL_Rect(0, 0, w, h)
            sdl2.SDL_UpdateTexture(
                self._texture, rect, arr.ctypes.data_as(ctypes.c_void_p), w * 4
            )
            full = (w, h) == self._tex_capacity
            self._src_rect = None if full else sdl2.SDL_Rect(0, 0, w, h)
            sdl2.SDL_RenderClear(self.renderer)
            sdl2.SDL_RenderCopy(self.renderer, self._texture, self._src_rect, None)
            sdl2.SDL_RenderPresent(self.renderer)
            return resized
        view, resized = locked
        np.copyto(view, arr, casting="unsafe")
        del view
        self.unlock_and_present()
        return resized

    def present_again(self) -> None:
        """Re-present the texture already uploaded, with no new upload.

        Costs one clear + one blit + one present; no allocation, no
        pixel copy. This is what an SDL_WINDOWEVENT_EXPOSED, a resize, or
        DisplayClient.request_repaint() needs — the frame has not
        changed, only the window's idea of what is on screen has.
        No-op before the first push_frame().
        """
        if self._layered is not None:
            self._layered.present_again()
            return
        if not self._texture or self._locked is not None:
            return
        sdl2.SDL_RenderClear(self.renderer)
        sdl2.SDL_RenderCopy(self.renderer, self._texture, self._src_rect, None)
        sdl2.SDL_RenderPresent(self.renderer)

    def size(self) -> tuple[int, int]:
        """The window's actual current size per SDL, not the texture's.

        These disagree whenever the window manager refused a
        SDL_SetWindowSize — which is silent, and which SDL_RenderCopy
        then papers over by stretching the texture to fit.
        """
        w = ctypes.c_int()
        h = ctypes.c_int()
        sdl2.SDL_GetWindowSize(self.window, ctypes.byref(w), ctypes.byref(h))
        return (w.value, h.value)

    def window_id(self) -> int:
        return int(sdl2.SDL_GetWindowID(self.window))

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def poll_events(self) -> list[dict[str, Any]]:
        """
        Drain all currently queued SDL events into a list of plain
        dicts. Non-blocking — returns immediately once the queue is
        empty, same contract as ``SDL_PollEvent``'s own return value,
        so the caller's asyncio loop (client.py) controls the actual
        poll cadence rather than this function blocking on it.
        """
        out: list[dict[str, Any]] = []
        event = sdl2.SDL_Event()
        while sdl2.SDL_PollEvent(ctypes.byref(event)) != 0:
            decoded = self._decode_event(event)
            if decoded is not None:
                out.append(decoded)
        return out

    def _decode_event(self, event: sdl2.SDL_Event) -> dict[str, Any] | None:
        t = event.type
        if t == sdl2.SDL_QUIT:
            return {"kind": "quit"}

        if t == sdl2.SDL_WINDOWEVENT:
            if _compat.LEGACY_EXPOSE:
                return None
            we = event.window
            if we.event == sdl2.SDL_WINDOWEVENT_CLOSE:
                return {"kind": "window", "event_type": "close", "window_id": int(we.windowID)}
            if we.event in (
                sdl2.SDL_WINDOWEVENT_EXPOSED,
                sdl2.SDL_WINDOWEVENT_SHOWN,
                sdl2.SDL_WINDOWEVENT_RESTORED,
            ):
                return {"kind": "window", "event_type": "expose", "window_id": int(we.windowID)}
            if we.event in (
                sdl2.SDL_WINDOWEVENT_SIZE_CHANGED,
                sdl2.SDL_WINDOWEVENT_RESIZED,
            ):
                return {
                    "kind": "window",
                    "event_type": "resize",
                    "window_id": int(we.windowID),
                    "width": int(we.data1),
                    "height": int(we.data2),
                }
            return None

        if t == sdl2.SDL_MOUSEBUTTONDOWN or t == sdl2.SDL_MOUSEBUTTONUP:
            b = event.button
            self._mouse.last_x, self._mouse.last_y = float(b.x), float(b.y)
            return {
                "kind": "mouse",
                "event_type": "down" if t == sdl2.SDL_MOUSEBUTTONDOWN else "up",
                "x": float(b.x),
                "y": float(b.y),
                "button": _SDL_BUTTON_MAP.get(b.button, b.button),
                "window_id": int(b.windowID),
            }

        if t == sdl2.SDL_MOUSEMOTION:
            m = event.motion
            self._mouse.last_x, self._mouse.last_y = float(m.x), float(m.y)
            return {
                "kind": "mouse",
                "event_type": "move",
                "x": float(m.x),
                "y": float(m.y),
                "button": 0,
                "window_id": int(m.windowID),
            }

        if t == sdl2.SDL_MOUSEWHEEL:
            w = event.wheel
            # SDL2's wheel.y is "lines/clicks", positive = away from
            # the user (scroll up) — matches the sign convention the
            # old GTK4 EventControllerScroll callback used, so
            # main.py's existing sC() callback needs no changes.
            return {
                "kind": "scroll",
                "dx": float(w.x),
                "dy": float(w.y),
                "window_id": int(w.windowID),
            }

        if t == sdl2.SDL_KEYDOWN or t == sdl2.SDL_KEYUP:
            k = event.key
            name = sdl2.SDL_GetKeyName(k.keysym.sym).decode(errors="replace")
            return {
                "kind": "key",
                "event_type": "down" if t == sdl2.SDL_KEYDOWN else "up",
                "key": name,
                "window_id": int(k.windowID),
            }

        return None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._layered is not None:
            self._layered.close()
            self._layered = None
        if self._texture:
            sdl2.SDL_DestroyTexture(self._texture)
            self._texture = None
        if self.renderer:
            sdl2.SDL_DestroyRenderer(self.renderer)
            self.renderer = None
        if self.window:
            sdl2.SDL_DestroyWindow(self.window)
            self.window = None
        # Otherwise a closed window still counts as live, alpha.prepare()
        # refuses to bounce SDL video, and an alpha window created after an
        # opaque one has closed keeps the 24-bit visual. discard(): close()
        # may run more than once.
        _LIVE_WINDOWS.discard(self)
