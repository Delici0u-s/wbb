"""
_wake.py — wake readers in *other processes* when a frame is committed.

`FrameBuffer.next_frame()` used to wait on a `threading.Condition`. That
only ever reaches waiters in the writer's own process: a reader that
attached by name from a second process was never notified and only saw
new frames when its wait timed out (4 fps for a DisplayClient, whose
park is 0.25 s).

The writer now bumps a 32-bit sequence word that lives in the shared
metadata segment. Readers wait for that word to change:

* Linux: `futex(FUTEX_WAIT)` on the word. Not the PRIVATE variant, so the
  kernel keys it on the physical page and a `FUTEX_WAKE` from the writer
  reaches waiters in every process that maps the segment. No polling.
* Elsewhere (or an architecture missing from the syscall table): the
  word is polled every `poll_interval` seconds. Waiters in the writer's
  own process are still woken immediately by the Condition in buffer.py.
"""

from __future__ import annotations

import ctypes
import logging
import platform
import sys
import time
from collections.abc import Callable

import numpy as np

log = logging.getLogger(__name__)

#: SYS_futex per Linux architecture (from each arch's unistd table).
_SYS_FUTEX = {
    "x86_64": 202,
    "amd64": 202,
    "i386": 240,
    "i686": 240,
    "aarch64": 98,
    "arm64": 98,
    "riscv64": 98,
    "armv7l": 240,
    "armv6l": 240,
    "ppc64le": 221,
    "ppc64": 221,
    "s390x": 238,
}
_FUTEX_WAIT = 0
_FUTEX_WAKE = 1
_WAKE_ALL = 2**31 - 1


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


_Futex = Callable[[int, int, int, "_Timespec | None"], int]


def _load_futex() -> _Futex | None:
    if not sys.platform.startswith("linux"):
        return None
    nr = _SYS_FUTEX.get(platform.machine().lower())
    if nr is None:
        log.debug("futex: no syscall number for %s; polling instead", platform.machine())
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        syscall = libc.syscall
    except (OSError, AttributeError):
        return None
    syscall.restype = ctypes.c_long

    def futex(addr: int, op: int, val: int, timeout: _Timespec | None) -> int:
        return int(
            syscall(
                ctypes.c_long(nr),
                ctypes.c_void_p(addr),
                ctypes.c_int(op),
                ctypes.c_int(val),
                ctypes.byref(timeout) if timeout is not None else None,
                None,
                ctypes.c_int(0),
            )
        )

    return futex


_futex = _load_futex()


def futex_available() -> bool:
    return _futex is not None


class SharedWake:
    """A sequence word in shared memory that readers can block on.

    `word` is a writable one-element uint32 numpy view into the shared
    segment (4-byte aligned). The caller owns its lifetime: drop it (and
    this object) before closing the segment.
    """

    def __init__(self, word: np.ndarray, poll_interval: float) -> None:
        if word.dtype != np.uint32 or word.shape != (1,):
            raise ValueError("word must be a one-element uint32 array")
        self._word: np.ndarray | None = word
        self._addr = word.ctypes.data
        self._poll_interval = poll_interval

    @property
    def blocking(self) -> bool:
        """True when wait() blocks in the kernel rather than polling."""
        return _futex is not None

    def value(self) -> int:
        word = self._word
        return int(word[0]) if word is not None else 0

    def bump(self) -> None:
        """Advance the sequence and wake every waiter (writer side)."""
        word = self._word
        if word is None:
            return
        word[0] = (int(word[0]) + 1) & 0xFFFFFFFF
        self.wake_all()

    def wake_all(self) -> None:
        """Wake every waiter without changing the sequence."""
        if _futex is not None and self._word is not None:
            _futex(self._addr, _FUTEX_WAKE, _WAKE_ALL, None)

    def wait(self, expected: int, timeout: float) -> None:
        """Block until the word differs from `expected`, a wake, or `timeout`.

        May return early (spurious wake); callers re-check their condition.
        """
        if timeout <= 0 or self._word is None:
            return
        if _futex is None:
            time.sleep(min(self._poll_interval, timeout))
            return
        ts = _Timespec(int(timeout), int((timeout - int(timeout)) * 1e9))
        _futex(self._addr, _FUTEX_WAIT, ctypes.c_int32(expected & 0xFFFFFFFF).value, ts)

    def release(self) -> None:
        """Drop the view so the segment can be unmapped."""
        self.wake_all()
        self._word = None
