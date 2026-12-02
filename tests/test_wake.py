"""next_frame() wake-ups: same process, other processes, wake() and close()."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
from helpers import random_rgba

from wbb import _wake
from wbb.buffer import FrameBuffer

#: next_frame's timeout in these tests. A waiter that is woken properly
#: returns long before it; one that is not returns at it.
PARK = 5.0
#: Generous bound on how fast a woken waiter returns (CI machines are slow).
WOKEN_WITHIN = 1.0


@pytest.fixture
def buf(shm_name):
    b = FrameBuffer(shm_name, 8, 4)
    yield b
    b.close()
    b.unlink()


async def _write_later(buf: FrameBuffer, frame: np.ndarray, delay: float) -> None:
    await asyncio.sleep(delay)
    buf.write(frame)


def test_same_process_wakes_on_write(buf, rng) -> None:
    async def main() -> tuple[float, int]:
        t = time.monotonic()
        writer = asyncio.create_task(_write_later(buf, random_rgba(rng, 8, 4), 0.1))
        frame = await buf.next_frame(timeout=PARK)
        await writer
        return time.monotonic() - t, frame.frame_id

    elapsed, fid = asyncio.run(main())
    assert fid == 1
    assert elapsed < WOKEN_WITHIN


def test_second_attachment_in_same_process_wakes(buf, shm_name, rng) -> None:
    reader = FrameBuffer(shm_name, 8, 4, attach=True)

    async def main() -> tuple[float, int]:
        t = time.monotonic()
        writer = asyncio.create_task(_write_later(buf, random_rgba(rng, 8, 4), 0.1))
        frame = await reader.next_frame(timeout=PARK)
        fid = frame.frame_id
        del frame
        await writer
        return time.monotonic() - t, fid

    try:
        elapsed, fid = asyncio.run(main())
    finally:
        reader.close()
    assert fid == 1
    assert elapsed < WOKEN_WITHIN


def test_other_process_wakes_on_write(buf, shm_name, rng) -> None:
    script = textwrap.dedent(f"""
        import asyncio, time, sys
        from wbb.buffer import FrameBuffer
        b = FrameBuffer({shm_name!r}, 8, 4, attach=True)
        print("ready", flush=True)
        async def main():
            t = time.monotonic()
            f = await b.next_frame(timeout={PARK})
            print(f.frame_id, time.monotonic() - t, flush=True)
            del f
        asyncio.run(main())
        b.close()
    """)
    proc = subprocess.Popen(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "ready"
    time.sleep(0.3)  # let the child park in next_frame
    buf.write(random_rgba(rng, 8, 4))
    out, _ = proc.communicate(timeout=PARK * 2)
    fid, elapsed = out.split()
    assert int(fid) == 1
    assert float(elapsed) < 0.3 + WOKEN_WITHIN


def test_wake_returns_same_frame_early(buf, rng) -> None:
    buf.write(random_rgba(rng, 8, 4))

    async def main() -> tuple[float, int]:
        loop = asyncio.get_running_loop()
        loop.call_later(0.1, buf.wake)
        t = time.monotonic()
        frame = await buf.next_frame(timeout=PARK)
        return time.monotonic() - t, frame.frame_id

    elapsed, fid = asyncio.run(main())
    assert fid == 1  # woken, not a new frame
    assert elapsed < WOKEN_WITHIN


def test_timeout_still_returns_current_frame(buf, rng) -> None:
    buf.write(random_rgba(rng, 8, 4))
    timeout = 0.2

    async def main() -> tuple[float, int]:
        t = time.monotonic()
        frame = await buf.next_frame(timeout=timeout)
        return time.monotonic() - t, frame.frame_id

    elapsed, fid = asyncio.run(main())
    assert fid == 1
    assert timeout * 0.9 <= elapsed < timeout + WOKEN_WITHIN


def test_shared_wake_rejects_wrong_word() -> None:
    with pytest.raises(ValueError):
        _wake.SharedWake(np.zeros(2, dtype=np.uint32), 0.01)
    with pytest.raises(ValueError):
        _wake.SharedWake(np.zeros(1, dtype=np.uint64), 0.01)


def test_shared_wake_polling_fallback(monkeypatch) -> None:
    """Without a futex, wait() sleeps at most one poll interval."""
    monkeypatch.setattr(_wake, "_futex", None)
    poll = 0.05
    w = _wake.SharedWake(np.zeros(1, dtype=np.uint32), poll)
    assert not w.blocking
    t = time.monotonic()
    w.wait(0, PARK)
    assert time.monotonic() - t < poll + WOKEN_WITHIN
    w.bump()
    assert w.value() == 1
