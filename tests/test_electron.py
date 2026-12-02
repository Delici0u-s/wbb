"""Electron backend: downloader, frame channel, and (if installed) live runs.

Nothing here downloads Electron. The downloader is exercised against a
fake archive; the live tests run only when Electron is already installed
(`python -m wbb.electron install`, or WBB_ELECTRON_PATH).
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import stat
import sys
import zipfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

from wbb import FrameBuffer
from wbb.browser import BrowserBridge
from wbb.electron import _fetch
from wbb.electron.__main__ import main as cli_main
from wbb.electron._channel import FrameChannel

# ---------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "plat,machine,expected",
    [("linux", "x86_64", "linux-x64"), ("linux", "aarch64", "linux-arm64"),
     ("darwin", "arm64", "darwin-arm64"), ("win32", "AMD64", "win32-x64")],
)
def test_target(plat, machine, expected) -> None:
    assert _fetch.target(plat, machine) == expected


def test_target_unsupported() -> None:
    with pytest.raises(_fetch.ElectronUnavailable):
        _fetch.target("linux", "mips")
    with pytest.raises(_fetch.ElectronUnavailable):
        _fetch.target("sunos5", "x86_64")


def test_every_target_has_a_checksum() -> None:
    for os_name in _fetch._BINARY:
        for arch in set(_fetch._ARCH.values()):
            assert f"{os_name}-{arch}" in _fetch._SHA256


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("WBB_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("WBB_ELECTRON_PATH", raising=False)
    return tmp_path


def _fake_archive() -> bytes:
    """A zip shaped like the platform's Electron release, binary executable."""
    tgt = _fetch.target()
    binary = _fetch._BINARY[tgt.split("-")[0]]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        info = zipfile.ZipInfo(binary)
        info.external_attr = (stat.S_IFREG | 0o755) << 16
        zf.writestr(info, b"#!/bin/sh\necho fake electron\n")
        zf.writestr("version", _fetch.ELECTRON_VERSION)
    return out.getvalue()


def _serve(monkeypatch, payload: bytes, sha: str) -> list[str]:
    requested: list[str] = []

    def download(url: str, dest: Path) -> None:
        requested.append(url)
        dest.write_bytes(payload)

    monkeypatch.setattr(_fetch, "_download", download)
    monkeypatch.setitem(_fetch._SHA256, _fetch.target(), sha)
    return requested


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS extracts with ditto")
def test_install_verifies_extracts_and_caches(cache, monkeypatch) -> None:
    payload = _fake_archive()
    requested = _serve(monkeypatch, payload, hashlib.sha256(payload).hexdigest())
    binary = _fetch.ensure_electron()
    assert binary.exists() and binary.is_relative_to(cache)
    if sys.platform != "win32":
        assert binary.stat().st_mode & stat.S_IXUSR
    assert _fetch.ensure_electron() == binary  # cached: no second download
    assert len(requested) == 1
    assert _fetch.ELECTRON_VERSION in requested[0]


def test_checksum_mismatch_installs_nothing(cache, monkeypatch) -> None:
    _serve(monkeypatch, _fake_archive(), "0" * 64)
    with pytest.raises(_fetch.ElectronUnavailable, match="verification"):
        _fetch.ensure_electron()
    assert _fetch.installed_binary() is None
    leftovers = [p for p in (cache / "electron").rglob("*") if p.is_file()]
    assert leftovers == []


def test_download_failure_is_explained(cache, monkeypatch) -> None:
    def fail(url: str, dest: Path) -> None:
        raise OSError("network down")

    monkeypatch.setattr(_fetch, "_download", fail)
    with pytest.raises(_fetch.ElectronUnavailable, match="WBB_ELECTRON_PATH"):
        _fetch.ensure_electron()


def test_env_override(tmp_path, monkeypatch) -> None:
    exe = tmp_path / "my-electron"
    exe.write_text("")
    monkeypatch.setenv("WBB_ELECTRON_PATH", str(exe))
    assert _fetch.ensure_electron() == exe
    monkeypatch.setenv("WBB_ELECTRON_PATH", str(tmp_path / "missing"))
    with pytest.raises(_fetch.ElectronUnavailable):
        _fetch.installed_binary()


def test_cli_path_when_not_installed(cache, capsys) -> None:
    assert cli_main(["path"]) == 1
    assert "python -m wbb.electron install" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Frame channel (no Electron: a fake client speaks the protocol)
# ---------------------------------------------------------------------------


def test_channel_protocol() -> None:
    async def main() -> None:
        frames: list[tuple[int, int, int, int]] = []
        ch = FrameChannel(2, 4 * 4 * 4, lambda *f: frames.append(f))
        port = await ch.start()
        cfg = ch.config()
        assert cfg["port"] == port and cfg["slots"] == 2
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await asyncio.wait_for(ch.connected.wait(), 2)

        # Electron's side: write pixels into slot 1, announce them.
        pixels = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
        with open(cfg["ring"], "r+b") as fh:  # noqa: ASYNC230 (tiny local file)
            fh.seek(1 * int(cfg["slotBytes"]))
            fh.write(pixels.tobytes())
        writer.write(b"F 0 1 3 2\n")
        await writer.drain()
        for _ in range(100):
            if frames:
                break
            await asyncio.sleep(0.01)
        assert frames == [(0, 1, 3, 2)]
        np.testing.assert_array_equal(ch.view(0, 1, 3, 2), pixels)
        assert ch.view(0, 0, 100, 100) is None  # larger than a slot

        ch.free(0, 1)
        ch.resize(8, 8, 0.5)  # needs a bigger ring
        ch.pause(True)
        lines = [await asyncio.wait_for(reader.readline(), 2) for _ in range(4)]
        assert lines[0] == b"A 0 1\n"
        assert lines[1].startswith(b"R 1 256 ")
        assert lines[2] == b"V 8 8 0.5\n"
        assert lines[3] == b"P 1\n"
        new_ring = Path(lines[1].split(b" ", 3)[3].strip().decode())
        assert new_ring.exists()

        writer.close()
        await ch.close()
        assert not Path(str(cfg["ring"])).exists() and not new_ring.exists()

    asyncio.run(main())


def test_backend_validation(shm_name) -> None:
    with FrameBuffer(shm_name, 4, 4) as buf, pytest.raises(ValueError):
        BrowserBridge(buf, backend="firefox")


# ---------------------------------------------------------------------------
# Live Electron
# ---------------------------------------------------------------------------

_PAGE = "data:text/html," + quote(
    "<body style='margin:0;background:transparent'><canvas id=c></canvas>"
    "<button id=b style='position:absolute;right:0;top:0;width:40px;height:30px'"
    " onclick='window.hits=(window.hits||0)+1'>b</button><script>"
    "const c=document.getElementById('c'),x=c.getContext('2d');"
    "c.width=innerWidth/2;c.height=innerHeight/2;let t=0;"
    "(function f(){t++;x.fillStyle='rgb('+(t*5)%255+',0,0)';x.fillRect(0,0,c.width,c.height);"
    "requestAnimationFrame(f)})()</script>"
)
_LIVE_SECONDS = 1.5


@pytest.mark.electron
@pytest.mark.parametrize("capture_scale", [1.0, 0.5])
def test_live_electron(shm_name, capture_scale) -> None:
    w, h = 200, 120

    async def main() -> dict[str, object]:
        cw, ch = BrowserBridge.capture_size_for(w, h, capture_scale)
        with FrameBuffer(shm_name, cw, ch) as fb:
            br = BrowserBridge(
                fb, width=w, height=h, backend="electron", transparent_background=True,
                screencast_max_fps=0, capture_scale=capture_scale,
            )
            async with br:
                await br.navigate(_PAGE)
                await asyncio.sleep(_LIVE_SECONDS)
                frame = fb.read()
                out: dict[str, object] = {
                    "fid": frame.frame_id,
                    "corner_alpha": int(frame.data[-1, -1, 3]),  # transparent quarter
                    "inner": await br.eval("innerWidth+'x'+innerHeight"),
                }
                del frame
                assert await br.click_element("#b")
                out["hits"] = await br.eval("window.hits||0")
                return out

    out = asyncio.run(main())
    assert int(out["fid"]) > 10  # type: ignore[call-overload]
    assert out["corner_alpha"] == 0
    assert out["inner"] == f"{w}x{h}"  # page laid out at full size at any capture scale
    assert out["hits"] == 1  # CDP input reaches the offscreen page


@pytest.mark.electron
def test_live_electron_pool_pause_resume(shm_name) -> None:
    from wbb.pool import BrowserPool

    options = {"backend": "electron", "screencast_max_fps": 0}

    async def main() -> tuple[int, int, int]:
        with FrameBuffer(shm_name, 64, 48) as fb:
            pool = BrowserPool(max_idle=1)
            br = await pool.acquire(fb, width=64, height=48, **options)
            await br.navigate(_PAGE)
            await asyncio.sleep(1)
            await pool.release(br)  # pauses painting
            await asyncio.sleep(0.5)
            paused_at = fb.read().frame_id
            await asyncio.sleep(0.5)
            still = fb.read().frame_id
            br2 = await pool.acquire(fb, width=64, height=48, **options)
            assert br2 is br  # the warm Electron was reused
            await br2.navigate(_PAGE)
            await asyncio.sleep(1)
            resumed = fb.read().frame_id
            await br2.stop()
            return paused_at, still, resumed

    paused_at, still, resumed = asyncio.run(main())
    assert still == paused_at
    assert resumed > still


@pytest.mark.electron
def test_live_default_backend_is_electron_when_installed(shm_name, monkeypatch) -> None:
    """With Electron installed, a plain BrowserBridge() renders with it and
    the page sees an ordinary Chrome user agent."""
    monkeypatch.delenv("WBB_BACKEND", raising=False)

    async def main() -> tuple[str, int, str]:
        with FrameBuffer(shm_name, 64, 48) as fb:
            async with BrowserBridge(fb, width=64, height=48, screencast_max_fps=0) as br:
                await br.navigate(_PAGE)
                await asyncio.sleep(_LIVE_SECONDS)
                return br.backend, fb.read().frame_id, await br.eval("navigator.userAgent")

    backend, fid, ua = asyncio.run(main())
    assert backend == "electron"
    assert fid > 10
    assert "Chrome/" in ua and "Electron" not in ua


@pytest.mark.chrome
def test_live_chrome_user_agent_is_not_headless(shm_name) -> None:
    async def main() -> str:
        with FrameBuffer(shm_name, 64, 48) as fb:
            async with BrowserBridge(fb, width=64, height=48, backend="chrome") as br:
                return str(await br.eval("navigator.userAgent"))

    ua = asyncio.run(main())
    assert "Chrome/" in ua and "HeadlessChrome" not in ua


_DIALOGS_JS = """setTimeout(() => {
  window.a = alert('hi'); window.c = confirm('ok?');
  try { window.p = prompt('name?') } catch (e) { window.p = 'unsupported' }
  window.done = 1 }, 10); 0"""
_STAY_PAGE = (
    "data:text/html,<script>onbeforeunload=e=>{e.preventDefault();e.returnValue='stay'}"
    "</script><body style='margin:0'><button style='width:40px;height:40px'>x</button>"
)


@pytest.mark.parametrize(
    "backend,prompt_result",
    [
        pytest.param("chrome", None, marks=pytest.mark.chrome),
        pytest.param("electron", "unsupported", marks=pytest.mark.electron),
    ],
)
def test_live_pages_never_wait_for_a_person(shm_name, backend, prompt_result) -> None:
    """Dialogs are answered and "leave this page?" never blocks navigate(),
    identically on both backends (Electron has no prompt() at all)."""

    async def main() -> tuple[object, ...]:
        with FrameBuffer(shm_name, 64, 48) as fb:
            async with BrowserBridge(fb, width=64, height=48, backend=backend) as br:
                await br.eval(_DIALOGS_JS)
                await asyncio.sleep(0.5)
                dialogs = await asyncio.wait_for(
                    br.eval("JSON.stringify([window.done, window.a, window.c, window.p])"), 5
                )
                await br.navigate(_STAY_PAGE)
                await asyncio.sleep(0.5)
                await br.click(5, 5)  # user activation: beforeunload is honoured
                await br.navigate("data:text/html,left")
                await asyncio.sleep(1)
                left = await asyncio.wait_for(br.eval("document.body.textContent"), 5)
                return dialogs, left

    dialogs, left = asyncio.run(main())
    assert json.loads(str(dialogs)) == [1, None, False, prompt_result]
    assert left == "left"
