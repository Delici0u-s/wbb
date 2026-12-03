"""backend="auto" and the things that make a backend work on any machine:
choosing, falling back, explaining launch failures, the ring file and the
downloader. Nothing here launches a browser or downloads anything."""

from __future__ import annotations

import asyncio
import logging
import ssl
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

from wbb import FrameBuffer, browser
from wbb.browser import BrowserBridge, BrowserExited
from wbb.electron import _channel, _fetch

# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A machine whose Chrome and Electron the test decides."""
    state = {"chrome": True, "electron": None, "supported": True}

    def find_chrome() -> str:
        if not state["chrome"]:
            raise FileNotFoundError("no chrome")
        return "/usr/bin/chrome"

    monkeypatch.setattr(browser, "_find_chrome", find_chrome)
    monkeypatch.setattr("wbb.electron.installed_binary", lambda: state["electron"])
    monkeypatch.setattr("wbb.electron.supported", lambda: state["supported"])
    monkeypatch.delenv(browser.BACKEND_ENV, raising=False)
    return state


def test_auto_prefers_installed_electron(machine) -> None:
    machine["electron"] = Path("/opt/electron")
    assert browser._auto_backend() == "electron"


def test_auto_uses_chrome_and_hints_once(machine, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        assert browser._auto_backend() == "chrome"
        assert browser._auto_backend() == "chrome"
    hints = [r for r in caplog.records if "wbb.electron install" in r.getMessage()]
    assert len(hints) == 1


def test_auto_no_hint_where_electron_has_no_build(machine, caplog) -> None:
    machine["supported"] = False
    with caplog.at_level(logging.WARNING):
        assert browser._auto_backend() == "chrome"
    assert not caplog.records


def test_auto_without_chrome_downloads_electron(machine) -> None:
    machine["chrome"] = False
    assert browser._auto_backend() == "electron"


def test_auto_with_neither_explains(machine) -> None:
    machine["chrome"] = False
    machine["supported"] = False
    with pytest.raises(FileNotFoundError, match="no Electron build"):
        browser._auto_backend()


def test_auto_skips_electron_after_it_failed(machine, monkeypatch) -> None:
    machine["electron"] = Path("/opt/electron")
    monkeypatch.setattr(browser._AutoState, "electron_failure", "boom")
    assert browser._auto_backend() == "chrome"
    machine["chrome"] = False
    with pytest.raises(FileNotFoundError, match="boom"):
        browser._auto_backend()


@pytest.mark.parametrize("value", ["chrome", "electron"])
def test_env_pins_auto(machine, monkeypatch, value) -> None:
    monkeypatch.setenv(browser.BACKEND_ENV, value)
    assert browser._auto_backend() == value


def test_env_rejects_unknown(machine, monkeypatch) -> None:
    monkeypatch.setenv(browser.BACKEND_ENV, "firefox")
    with pytest.raises(ValueError, match=browser.BACKEND_ENV):
        browser._auto_backend()


@pytest.mark.parametrize(
    "transparent,gpu,no_gpu_seen,expected",
    [
        (True, "off", False, "chrome"),  # Electron's alpha-capable software path costs ~4 cores
        (True, "auto", True, "chrome"),
        (True, "auto", False, "electron"),
        (False, "off", True, "electron"),  # opaque software Electron is the cheapest of all
    ],
)
def test_auto_avoids_expensive_software_alpha(
    machine, monkeypatch, transparent, gpu, no_gpu_seen, expected
) -> None:
    machine["electron"] = Path("/opt/electron")
    monkeypatch.setattr(browser._AutoState, "electron_software", no_gpu_seen)
    assert browser._auto_backend(transparent, gpu) == expected


# ---------------------------------------------------------------------------
# Falling back
# ---------------------------------------------------------------------------


def _bridge_with_fake_launch(
    shm_name, monkeypatch, fail: set[str], gpu_renderer: str | None = "GPU", **kwargs
) -> tuple[BrowserBridge, list]:
    launched: list[str] = []

    async def launch(self) -> None:
        launched.append(self._backend)
        if self._backend in fail:
            raise BrowserExited(f"{self._backend} broke", [])
        self._gpu_renderer = gpu_renderer

    async def stop(self) -> None:
        pass

    monkeypatch.setattr(BrowserBridge, "_launch_checking_gpu", launch)
    monkeypatch.setattr(BrowserBridge, "stop", stop)
    fb = FrameBuffer(shm_name, 4, 4)
    return BrowserBridge(fb, width=4, height=4, **kwargs), launched


def test_auto_falls_back_to_chrome(machine, shm_name, monkeypatch, caplog) -> None:
    machine["electron"] = Path("/opt/electron")
    br, launched = _bridge_with_fake_launch(shm_name, monkeypatch, {"electron"})
    assert br.backend == "auto"
    with caplog.at_level(logging.WARNING):
        asyncio.run(br._launch_backend())
    assert launched == ["electron", "chrome"]
    assert br.backend == "chrome"
    assert browser._AutoState.electron_failure == "electron broke"
    assert any("electron broke" in r.getMessage() for r in caplog.records)
    br.buffer.close()


def test_auto_reraises_without_chrome(machine, shm_name, monkeypatch) -> None:
    machine["chrome"] = False
    br, launched = _bridge_with_fake_launch(shm_name, monkeypatch, {"electron"})
    with pytest.raises(BrowserExited):
        asyncio.run(br._launch_backend())
    assert launched == ["electron"]
    br.buffer.close()


def test_explicit_backend_never_falls_back(machine, shm_name, monkeypatch) -> None:
    br, launched = _bridge_with_fake_launch(shm_name, monkeypatch, {"electron"})
    br._backend_choice = br._backend = "electron"
    with pytest.raises(BrowserExited):
        asyncio.run(br._launch_backend())
    assert launched == ["electron"]
    br.buffer.close()


# ---------------------------------------------------------------------------
# Explaining launch failures
# ---------------------------------------------------------------------------

_LOADER_ERROR = (
    "electron: error while loading shared libraries: libgtk-3.so.0: "
    "cannot open shared object file: No such file or directory"
)


def test_missing_library_is_named(monkeypatch) -> None:
    monkeypatch.setattr(browser.shutil, "which", lambda name: None)  # no ldd
    exc = browser._launch_failure("Electron", "/x/electron", 127, [_LOADER_ERROR])
    assert exc.missing_libraries == ["libgtk-3.so.0"]
    assert "libgtk-3.so.0" in str(exc) and "backend='chrome'" in str(exc)
    assert "code 127" in str(exc)


def test_missing_libraries_listed_by_ldd(monkeypatch) -> None:
    ldd_out = "\tlibgtk-3.so.0 => not found\n\tlibc.so.6 => /lib/libc.so.6\n\tlibnss3.so => not found\n"
    monkeypatch.setattr(browser.shutil, "which", lambda name: "/usr/bin/ldd")
    monkeypatch.setattr(
        browser.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=ldd_out),
    )
    exc = browser._launch_failure("Electron", "/x/electron", 127, [_LOADER_ERROR])
    assert exc.missing_libraries == ["libgtk-3.so.0", "libnss3.so"]


def test_read_devtools_url_reports_exit(shm_name, monkeypatch) -> None:
    monkeypatch.setattr(browser.shutil, "which", lambda name: None)
    with FrameBuffer(shm_name, 4, 4) as fb:
        br = BrowserBridge(fb, width=4, height=4, backend="electron")
        br._proc = subprocess.Popen(
            [sys.executable, "-c", f"import sys; sys.stderr.write({_LOADER_ERROR!r} + '\\n'); sys.exit(127)"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        with pytest.raises(BrowserExited, match="libgtk-3.so.0") as info:
            br._read_devtools_url()
        assert info.value.missing_libraries == ["libgtk-3.so.0"]
        br._proc.stdout.close()  # type: ignore[union-attr]
        br._proc.stderr.close()  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Ring file
# ---------------------------------------------------------------------------


def test_ring_falls_back_when_shm_is_full(tmp_path, monkeypatch) -> None:
    shm = tmp_path / "shm"
    shm.mkdir()
    spill = tmp_path / "tmp"
    spill.mkdir()
    monkeypatch.setattr(_channel, "_SHM_DIR", shm)
    monkeypatch.setattr(_channel.tempfile, "gettempdir", lambda: str(spill))
    real = getattr(_channel.os, "posix_fallocate", None)

    def fallocate(fd: int, offset: int, size: int) -> None:
        if Path(f"/proc/self/fd/{fd}").resolve().parent == shm:
            raise OSError(28, "No space left on device")
        if real is not None:
            real(fd, offset, size)

    monkeypatch.setattr(_channel.os, "posix_fallocate", fallocate, raising=False)
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("needs /proc to tell the directories apart")
    ring = _channel._Ring(0, 2, 64)
    try:
        assert ring.path.parent == spill
        assert list(shm.iterdir()) == []  # the failed attempt left nothing
    finally:
        ring.close()


# ---------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------


def test_download_url_default_and_mirror(monkeypatch) -> None:
    monkeypatch.delenv("ELECTRON_MIRROR", raising=False)
    monkeypatch.delenv("ELECTRON_CUSTOM_DIR", raising=False)
    v = _fetch.ELECTRON_VERSION
    assert _fetch.download_url(v, "linux-x64") == (
        f"https://github.com/electron/electron/releases/download/v{v}/electron-v{v}-linux-x64.zip"
    )
    monkeypatch.setenv("ELECTRON_MIRROR", "https://mirror.example/electron/")
    monkeypatch.setenv("ELECTRON_CUSTOM_DIR", "{{ version }}")
    assert _fetch.download_url(v, "linux-x64") == (
        f"https://mirror.example/electron/{v}/electron-v{v}-linux-x64.zip"
    )


@pytest.fixture
def no_sleep(monkeypatch) -> None:
    monkeypatch.setattr(_fetch.time, "sleep", lambda s: None)


def test_download_retries_transient_errors(tmp_path, monkeypatch, no_sleep) -> None:
    calls: list[int] = []

    def once(url: str, dest: Path, ctx: ssl.SSLContext) -> None:
        calls.append(1)
        if len(calls) < _fetch._DOWNLOAD_ATTEMPTS:
            raise urllib.error.URLError("connection reset")
        dest.write_bytes(b"ok")

    monkeypatch.setattr(_fetch, "_download_once", once)
    _fetch._download("https://x/e.zip", tmp_path / "e.zip")
    assert len(calls) == _fetch._DOWNLOAD_ATTEMPTS


def test_download_does_not_retry_not_found(tmp_path, monkeypatch, no_sleep) -> None:
    calls: list[int] = []

    def once(url: str, dest: Path, ctx: ssl.SSLContext) -> None:
        calls.append(1)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(_fetch, "_download_once", once)
    with pytest.raises(urllib.error.HTTPError):
        _fetch._download("https://x/e.zip", tmp_path / "e.zip")
    assert len(calls) == 1


def test_download_tries_next_certificate_store(tmp_path, monkeypatch, no_sleep) -> None:
    stores = [ssl.create_default_context(), ssl.create_default_context()]
    used: list[ssl.SSLContext] = []

    def once(url: str, dest: Path, ctx: ssl.SSLContext) -> None:
        used.append(ctx)
        if ctx is stores[0]:
            raise urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer"))
        dest.write_bytes(b"ok")

    monkeypatch.setattr(_fetch, "_ssl_contexts", lambda: stores)
    monkeypatch.setattr(_fetch, "_download_once", once)
    _fetch._download("https://x/e.zip", tmp_path / "e.zip")
    assert used == stores


def test_unwritable_cache_is_explained(tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("WBB_CACHE_DIR", str(blocker / "below-a-file"))
    monkeypatch.delenv("WBB_ELECTRON_PATH", raising=False)
    with pytest.raises(_fetch.ElectronUnavailable, match="WBB_CACHE_DIR"):
        _fetch.ensure_electron()


@pytest.fixture
def fake_release(tmp_path, monkeypatch) -> Path:
    """ensure_electron() against a tiny local "release" instead of GitHub.
    Returns the install directory it will use."""
    import hashlib
    import zipfile

    tgt = _fetch.target()
    binary = _fetch._BINARY[tgt.split("-")[0]]
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(binary, b"#!/bin/sh\n")
    data = archive.read_bytes()

    monkeypatch.setenv("WBB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("WBB_ELECTRON_PATH", raising=False)
    monkeypatch.setitem(_fetch._SHA256, tgt, hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(_fetch, "_download", lambda url, dest: dest.write_bytes(data))
    if tgt.startswith("darwin"):  # ditto is macOS-only; zipfile is enough here
        monkeypatch.setattr(
            _fetch, "_extract",
            lambda a, d, os_name: zipfile.ZipFile(a).extractall(d),
        )
    return _fetch._install_dir(_fetch.ELECTRON_VERSION, tgt)


def test_install_replaces_an_incomplete_install(fake_release) -> None:
    """A folder left without the binary (an interrupted install, a manual
    delete) is replaced, not mistaken for another process's finished one."""
    fake_release.mkdir(parents=True)
    (fake_release / "leftover").write_text("")
    binary = _fetch.ensure_electron()
    assert binary.exists()
    assert not (fake_release / "leftover").exists()


def test_install_twice_downloads_once(fake_release, monkeypatch) -> None:
    first = _fetch.ensure_electron()
    monkeypatch.setattr(_fetch, "_download", lambda url, dest: pytest.fail("downloaded again"))
    assert _fetch.ensure_electron() == first


@pytest.mark.parametrize("transparent,expected", [(True, ["electron", "chrome"]), (False, ["electron"])])
def test_auto_learns_there_is_no_gpu(machine, shm_name, monkeypatch, transparent, expected) -> None:
    machine["electron"] = Path("/opt/electron")
    br, launched = _bridge_with_fake_launch(
        shm_name, monkeypatch, set(), gpu_renderer=None, transparent_background=transparent
    )
    asyncio.run(br._launch_backend())
    assert launched == expected
    assert browser._AutoState.electron_software
    br.buffer.close()
