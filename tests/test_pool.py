"""BrowserPool reuses a warm bridge only for a request with the same launch
options (size aside). No browser is started: bridges are stand-ins."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from wbb import pool as pool_mod
from wbb.pool import BrowserPool, ChromePool


class FakeBridge:
    def __init__(self, buffer: Any, **kwargs: Any) -> None:
        self._buf = buffer
        self.kwargs = kwargs
        self._width = kwargs.get("width", 1280)
        self._height = kwargs.get("height", 720)
        self.stopped = False

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        self.stopped = True

    async def set_viewport(self, w: int, h: int) -> None:
        self._width, self._height = w, h

    async def navigate(self, url: str) -> None:
        pass

    async def _restart_screencast(self) -> None:
        pass

    async def _pause_frames(self) -> None:
        pass

    def _clear_hooks(self) -> None:
        pass


@pytest.fixture(autouse=True)
def fake_bridge(monkeypatch) -> None:
    monkeypatch.setattr(pool_mod, "BrowserBridge", FakeBridge)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_reuses_for_same_options_and_reapplies_size() -> None:
    async def main() -> None:
        pool = BrowserPool()
        a = await pool.acquire("buf1", width=100, height=50, backend="electron")
        await pool.release(a)
        b = await pool.acquire("buf2", width=300, height=200, backend="electron")
        assert b is a
        assert (b._width, b._height, b._buf) == (300, 200, "buf2")

    run(main())


@pytest.mark.parametrize(
    "first,second",
    [
        ({"backend": "electron"}, {"backend": "chrome"}),
        ({"backend": "auto"}, {"backend": "electron"}),
        ({}, {"transparent_background": True}),
        ({"capture_scale": 0.5}, {"capture_scale": 1.0}),
    ],
)
def test_never_reuses_for_other_options(first, second) -> None:
    async def main() -> None:
        pool = BrowserPool()
        a = await pool.acquire("buf", **first)
        await pool.release(a)
        b = await pool.acquire("buf", **second)
        assert b is not a
        assert not a.stopped  # still idle, available for its own options

    run(main())


def test_foreign_bridge_is_stopped_not_pooled() -> None:
    async def main() -> None:
        pool = BrowserPool()
        own = FakeBridge("buf")
        await pool.release(own)  # type: ignore[arg-type]
        assert own.stopped
        assert await pool.acquire("buf") is not own

    run(main())


def test_full_pool_stops_extra_bridges() -> None:
    async def main() -> None:
        pool = BrowserPool(max_idle=1)
        a = await pool.acquire("buf")
        b = await pool.acquire("buf")
        await pool.release(a)
        await pool.release(b)
        assert not a.stopped and b.stopped

    run(main())


def test_old_name_still_works() -> None:
    assert ChromePool is BrowserPool
