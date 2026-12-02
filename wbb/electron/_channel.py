"""
_channel.py — the Python end of the Electron frame channel (see main.js).

* A ring file of `slots` frame-sized slots, memory-mapped here and written
  by Electron with plain file writes (Node has no shared-memory API; a
  file in /dev/shm *is* shared memory on Linux, and elsewhere the OS page
  cache keeps a temp file in memory).
* A loopback TCP socket: Electron announces "F <ring> <slot> <w> <h>",
  Python frees slots with "A <ring> <slot>" and sends commands. TCP on
  127.0.0.1 because it is the one socket type both Node and asyncio
  support on every OS.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import mmap
import os
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: Where ring files go: RAM-backed /dev/shm when the OS has it.
_SHM_DIR = Path("/dev/shm")

FrameCallback = Callable[[int, int, int, int], None]


def _ring_dirs() -> list[Path]:
    """Candidate directories for ring files, best first."""
    dirs = [_SHM_DIR] if _SHM_DIR.is_dir() else []
    return [*dirs, Path(tempfile.gettempdir())]


def _create_ring_file(name: str, size: int) -> Path:
    """Create a ring file of `size` bytes with its space reserved.

    Reserving (posix_fallocate) makes a full /dev/shm (64 MB in a default
    Docker container) fail here, where the next directory can be tried,
    instead of as a crash on some later frame write.
    """
    errors: list[str] = []
    for base in _ring_dirs():
        path = base / name
        try:
            with path.open("wb") as fh:
                fh.truncate(size)
                if hasattr(os, "posix_fallocate"):
                    os.posix_fallocate(fh.fileno(), 0, size)
        except OSError as exc:
            errors.append(f"{base}: {exc}")
            with contextlib.suppress(OSError):
                path.unlink()
            continue
        return path
    raise OSError(f"no room for a {size}-byte frame ring ({'; '.join(errors)})")


class _Ring:
    def __init__(self, ring_id: int, slots: int, slot_bytes: int) -> None:
        self.id = ring_id
        self.slot_bytes = slot_bytes
        size = max(1, slots * slot_bytes)
        self.path = _create_ring_file(f"wbb_electron_{uuid.uuid4().hex[:12]}_{ring_id}", size)
        self._file = self.path.open("r+b")
        self.map: mmap.mmap | None = mmap.mmap(self._file.fileno(), size)

    def view(self, slot: int, w: int, h: int) -> np.ndarray:
        assert self.map is not None
        return np.frombuffer(
            self.map, dtype=np.uint8, count=w * h * 4, offset=slot * self.slot_bytes
        ).reshape(h, w, 4)

    def close(self) -> None:
        if self.map is not None:
            with contextlib.suppress(BufferError):
                self.map.close()
                self.map = None
        self._file.close()
        with contextlib.suppress(OSError):
            self.path.unlink()


class FrameChannel:
    """Ring file + socket server for one Electron process."""

    def __init__(self, slots: int, slot_bytes: int, on_frame: FrameCallback) -> None:
        self.slots = slots
        self._on_frame = on_frame
        self._rings = {0: _Ring(0, slots, slot_bytes)}
        self._current = 0
        self._server: asyncio.base_events.Server | None = None
        self._writer: asyncio.StreamWriter | None = None
        self.connected = asyncio.Event()
        self.port = 0

    # -- setup / teardown ---------------------------------------------------

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self.port

    def config(self) -> dict[str, object]:
        ring = self._rings[self._current]
        return {"port": self.port, "ring": str(ring.path), "slots": self.slots,
                "slotBytes": ring.slot_bytes}

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._writer is not None:  # only the Electron process we started
            writer.close()
            return
        self._writer = writer
        self.connected.set()
        try:
            while line := await reader.readline():
                parts = line.split()
                if len(parts) == 5 and parts[0] == b"F":
                    self._on_frame(*(int(p) for p in parts[1:]))
        except (ConnectionError, asyncio.IncompleteReadError):
            pass

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            with contextlib.suppress(Exception):
                await self._writer.wait_closed()
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
        for ring in self._rings.values():
            ring.close()
        self._rings.clear()

    # -- frames ---------------------------------------------------------------

    def view(self, ring_id: int, slot: int, w: int, h: int) -> np.ndarray | None:
        """The pixels of one announced frame (BGRA, premultiplied), or None
        if its ring was already dropped."""
        ring = self._rings.get(ring_id)
        if ring is None or ring.map is None or w * h * 4 > ring.slot_bytes:
            return None
        return ring.view(slot, w, h)

    def free(self, ring_id: int, slot: int) -> None:
        self._command(f"A {ring_id} {slot}")

    # -- commands -------------------------------------------------------------

    def _command(self, line: str) -> None:
        if self._writer is not None and not self._writer.is_closing():
            self._writer.write(line.encode() + b"\n")

    def resize(self, width: int, height: int, zoom: float) -> None:
        """Window size in pixels and page zoom; grows the ring if needed."""
        needed = width * height * 4
        if needed > self._rings[self._current].slot_bytes:
            new_id = self._current + 1
            ring = _Ring(new_id, self.slots, needed)
            self._rings[new_id] = ring
            # The previous ring stays mapped until close(): frames already
            # announced from it may still be being copied.
            self._current = new_id
            self._command(f"R {new_id} {needed} {ring.path}")
        self._command(f"V {width} {height} {zoom!r}")

    def pause(self, paused: bool) -> None:
        self._command(f"P {1 if paused else 0}")


def ring_dir() -> str:
    """Directory ring files are created in first (for diagnostics)."""
    return str(_ring_dirs()[0])


__all__ = ["FrameChannel", "ring_dir"]
