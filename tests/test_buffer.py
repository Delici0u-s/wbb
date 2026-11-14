from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from helpers import random_rgba

from wbb.buffer import FrameBuffer


@pytest.fixture
def make_buffer(shm_name):
    made: list[FrameBuffer] = []

    def make(width: int, height: int, **kw) -> FrameBuffer:
        buf = FrameBuffer(shm_name, width, height, **kw)
        made.append(buf)
        return buf

    yield make
    for buf in reversed(made):
        buf.close()
    for buf in made:
        if not buf._attach:
            buf.unlink()


@pytest.mark.parametrize("w,h", [(1, 1), (17, 3), (320, 180)])
def test_write_read_roundtrip(make_buffer, rng, w, h) -> None:
    buf = make_buffer(w, h)
    for expected_id in (1, 2, 3):  # crosses both halves of the double buffer
        frame = random_rgba(rng, w, h)
        assert buf.write(frame) == expected_id
        got = buf.read()
        assert got.frame_id == expected_id
        np.testing.assert_array_equal(got.data, frame)
        assert not got.data.flags.writeable
        del got


def test_wrong_shape_rejected(make_buffer, rng) -> None:
    buf = make_buffer(8, 4)
    with pytest.raises(ValueError):
        buf.write(random_rgba(rng, 4, 8))


def test_second_instance_attaches_to_same_data(make_buffer, rng) -> None:
    owner = make_buffer(6, 5)
    reader = make_buffer(6, 5, attach=True)
    frame = random_rgba(rng, 6, 5)
    owner.write(frame)
    got = reader.read()
    np.testing.assert_array_equal(got.data, frame)
    del got


def test_copy_latest_is_detached(make_buffer, rng) -> None:
    buf = make_buffer(5, 5)
    first = random_rgba(rng, 5, 5)
    buf.write(first)
    snap = buf.copy_latest()
    assert snap is not None
    buf.write(random_rgba(rng, 5, 5))
    buf.write(random_rgba(rng, 5, 5))
    np.testing.assert_array_equal(snap.data, first)


def test_next_frame_wakes_on_write_and_returns_current_on_timeout(make_buffer, rng) -> None:
    buf = make_buffer(4, 4)
    buf.write(random_rgba(rng, 4, 4))

    async def scenario() -> None:
        # Idle: returns what is committed instead of raising.
        assert (await buf.next_frame(timeout=0.05)).frame_id == 1

        async def write_soon() -> None:
            await asyncio.sleep(0.05)
            buf.write(random_rgba(rng, 4, 4))

        writer = asyncio.create_task(write_soon())
        t0 = time.monotonic()
        frame = await buf.next_frame(timeout=5.0)
        await writer
        assert frame.frame_id == 2
        assert time.monotonic() - t0 < 5.0  # woken by the write, not the timeout

    asyncio.run(scenario())
