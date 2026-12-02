"""BrowserBridge frame handling: ordering, ack pacing, message sniffing, GPU options.

The unit tests drive `_on_screencast_frame` directly with a stand-in
decoder, so they need no Chrome. The `chrome` tests start a real one.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from urllib.parse import quote

import numpy as np
import pytest

from wbb import browser
from wbb.browser import BrowserBridge
from wbb.buffer import FrameBuffer

W, H = 4, 3


@pytest.fixture
def buf(shm_name):
    b = FrameBuffer(shm_name, W, H)
    yield b
    b.close()
    b.unlink()


def _fake_decoder(monkeypatch) -> None:
    """parse_and_decode stand-in: sleeps `delay`, returns a frame filled with `value`."""

    def decode(message: Any, width: int, height: int):
        params = json.loads(message)["params"] if isinstance(message, str) else message
        time.sleep(params["delay"])
        return params, np.full((height, width, 4), params["value"], np.uint8), None

    monkeypatch.setattr(browser, "parse_and_decode", decode)


def _record_acks(br: BrowserBridge) -> list[tuple[Any, float]]:
    acks: list[tuple[Any, float]] = []

    async def send_nowait(method: str, **params: Any) -> None:
        if method == "Page.screencastFrameAck":
            acks.append((params["sessionId"], time.monotonic()))

    br._send_nowait = send_nowait  # type: ignore[method-assign]
    return acks


def test_slow_older_frame_never_overwrites_newer(monkeypatch, buf) -> None:
    _fake_decoder(monkeypatch)
    br = BrowserBridge(buf, width=W, height=H, screencast_max_fps=0)
    acks = _record_acks(br)

    async def main() -> None:
        await asyncio.gather(
            br._on_screencast_frame({"delay": 0.3, "value": 1, "sessionId": 1}, 1),
            br._on_screencast_frame({"delay": 0.0, "value": 2, "sessionId": 2}, 2),
        )

    asyncio.run(main())
    frame = buf.read()
    assert int(frame.data[0, 0, 0]) == 2
    assert frame.frame_id == 1  # only the newer frame was written
    del frame
    assert br.stale_frames_dropped == 1
    assert sorted(a[0] for a in acks) == [1, 2]  # the dropped frame is still acked


def test_raw_message_is_parsed_off_loop(monkeypatch, buf) -> None:
    _fake_decoder(monkeypatch)
    br = BrowserBridge(buf, width=W, height=H, screencast_max_fps=0)
    acks = _record_acks(br)
    raw = json.dumps({"method": "Page.screencastFrame",
                      "params": {"delay": 0, "value": 9, "sessionId": 5}})
    asyncio.run(br._on_screencast_frame(raw, 1))
    frame = buf.read()
    assert int(frame.data[0, 0, 0]) == 9
    del frame
    assert [a[0] for a in acks] == [5]


def test_decode_error_still_acks(monkeypatch, buf) -> None:
    def broken(message: Any, width: int, height: int):
        return message, None, ValueError("bad image")

    monkeypatch.setattr(browser, "parse_and_decode", broken)
    br = BrowserBridge(buf, width=W, height=H, screencast_max_fps=0)
    acks = _record_acks(br)
    asyncio.run(br._on_screencast_frame({"sessionId": 4}, 1))
    assert [a[0] for a in acks] == [4]
    assert buf.read().frame_id == 0


#: How early an ack may look: asyncio may run a timer a little early, and
#: both timestamps are rounded to the monotonic clock's tick (15.6 ms on
#: Windows, nanoseconds on Linux), so the tolerance comes from the clock.
_TIMER_EARLY = 0.005 + 2 * time.get_clock_info("monotonic").resolution


@pytest.mark.parametrize("frames", [2, 5])
def test_acks_respect_fps_cap_when_frames_finish_together(buf, frames) -> None:
    fps = 20
    br = BrowserBridge(buf, width=W, height=H, screencast_max_fps=fps)
    acks = _record_acks(br)

    start = 0.0

    async def main() -> None:
        nonlocal start
        start = time.monotonic()
        await asyncio.gather(*(br._paced_ack(i) for i in range(frames)))

    asyncio.run(main())
    # Ack k is due k intervals after the start. Timer slack can delay any
    # one ack (so a single gap may be short after a late one), but none may
    # come early; asyncio allows a timer up to its clock resolution early.
    early = np.array(sorted(t for _, t in acks)) - start - np.arange(frames) / fps
    assert (early >= -_TIMER_EARLY).all(), early


def test_no_cap_acks_immediately(buf) -> None:
    br = BrowserBridge(buf, width=W, height=H, screencast_max_fps=0)
    acks = _record_acks(br)
    t = time.monotonic()
    asyncio.run(asyncio.wait_for(br._paced_ack(1), timeout=1))
    assert acks and acks[0][1] - t < 0.5


@pytest.mark.parametrize("method_first", [True, False])
def test_frame_message_sniffing(method_first) -> None:
    payload = {"data": "A" * 10_000, "sessionId": 1}
    msg = ({"method": "Page.screencastFrame", "params": payload} if method_first
           else {"params": payload, "method": "Page.screencastFrame"})
    assert browser._is_frame_message(json.dumps(msg, separators=(",", ":")))


def test_frame_marker_inside_a_string_value_is_not_a_frame() -> None:
    # A CDP response whose *value* mentions the event: the quotes are
    # escaped in JSON, so it must not be taken for a frame.
    msg = {"id": 3, "result": {"value": '"method":"Page.screencastFrame"'}}
    assert not browser._is_frame_message(json.dumps(msg, separators=(",", ":")))


def test_gpu_args_per_platform() -> None:
    assert "--use-angle=gl-egl" in browser._gpu_args("linux")
    assert "--use-angle=gl-egl" not in browser._gpu_args("win32")
    assert "--disable-gpu" not in browser._gpu_args("darwin")


@pytest.mark.parametrize(
    "renderer,software",
    [
        (None, True),
        ("", True),
        ("ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)), SwiftShader driver)", True),
        ("llvmpipe (LLVM 17.0.6, 256 bits)", True),
        ("ANGLE (NVIDIA Corporation, NVIDIA GeForce RTX 4060 Ti/PCIe/SSE2, OpenGL ES 3.2)", False),
        ("ANGLE (Intel, Intel(R) UHD Graphics 620 Direct3D11 vs_5_0 ps_5_0)", False),
    ],
)
def test_software_renderer_detection(renderer, software) -> None:
    assert browser._is_software_renderer(renderer) is software


def test_option_validation(buf) -> None:
    with pytest.raises(ValueError):
        BrowserBridge(buf, gpu="maybe")
    with pytest.raises(ValueError):
        BrowserBridge(buf, screencast_frames_in_flight=0)
    for bad in (0, -0.5, 1.5):
        with pytest.raises(ValueError):
            BrowserBridge(buf, capture_scale=bad)


@pytest.mark.parametrize(
    "w,h,scale,expected",
    [(2560, 1440, 0.5, (1280, 720)), (1366, 768, 0.5, (683, 384)), (1001, 777, 0.5, (500, 388)),
     (3, 3, 0.01, (1, 1)), (1280, 720, 1.0, (1280, 720))],
)
def test_capture_size(w, h, scale, expected) -> None:
    # Matches what Chrome delivers for maxWidth/maxHeight (checked live
    # for these sizes): a mismatch would cost a resize on every frame.
    assert BrowserBridge.capture_size_for(w, h, scale) == expected


def test_capture_size_follows_viewport(shm_name) -> None:
    with FrameBuffer(shm_name, 640, 360) as fb:
        br = BrowserBridge(fb, width=1280, height=720, capture_scale=0.5)
        assert br.capture_size == (640, 360)


@pytest.mark.chrome
def test_live_capture_scale(shm_name) -> None:
    w, h, scale = 200, 120, 0.5

    async def main() -> int:
        cw, ch = BrowserBridge.capture_size_for(w, h, scale)
        with FrameBuffer(shm_name, cw, ch) as fb:
            br = BrowserBridge(fb, width=w, height=h, capture_scale=scale, gpu="off")
            async with br:
                await br.navigate(_ANIMATED)
                await _await_frames(fb)
                return fb.read().frame_id

    assert asyncio.run(main()) > 1


# ---------------------------------------------------------------------------
# Live Chrome
# ---------------------------------------------------------------------------

#: A page that changes every animation frame, so the screencast keeps
#: sending; its bottom-right quarter stays transparent.
_ANIMATED = "data:text/html," + quote(
    "<body style='margin:0;background:transparent'><canvas id=c></canvas><script>"
    "const c=document.getElementById('c'),x=c.getContext('2d');"
    "c.width=innerWidth;c.height=innerHeight;let t=0;"
    "(function f(){t++;x.clearRect(0,0,c.width,c.height);"
    "x.fillStyle='rgb('+(t*5)%255+',0,0)';x.fillRect(0,0,c.width/2,c.height/2);"
    "requestAnimationFrame(f)})()</script>"
)
#: Frames a live test waits for, and the most it waits: a cold browser on a
#: slow CI machine can take seconds before its first frame.
_LIVE_FRAMES = 3
_LIVE_TIMEOUT = 20.0


async def _await_frames(fb: FrameBuffer) -> None:
    """Return once the buffer has had `_LIVE_FRAMES` frames, or on timeout
    (the caller's assertion then reports what did arrive)."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _LIVE_TIMEOUT
    while fb.read().frame_id < _LIVE_FRAMES and loop.time() < deadline:
        await fb.next_frame(timeout=deadline - loop.time())


@pytest.mark.chrome
@pytest.mark.parametrize("gpu", ["off", "auto"])
def test_live_screencast(shm_name, gpu) -> None:
    w, h = 96, 64

    async def main() -> tuple[int, str | None, int]:
        with FrameBuffer(shm_name, w, h) as fb:
            br = BrowserBridge(
                fb, width=w, height=h, screencast_format="png", transparent_background=True,
                screencast_frames_in_flight=2, gpu=gpu,
            )
            async with br:
                await br.navigate(_ANIMATED)
                await _await_frames(fb)
                frame = fb.read()
                fid = frame.frame_id
                transparent_corner = int(frame.data[-1, -1, 3])
                del frame
                return fid, br.gpu_renderer, transparent_corner

    fid, renderer, corner_alpha = asyncio.run(main())
    assert fid > 1
    assert corner_alpha == 0  # transparency survives either renderer
    if gpu == "off":
        assert renderer is None
    else:
        assert renderer is None or not browser._is_software_renderer(renderer)
