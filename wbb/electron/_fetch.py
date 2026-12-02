"""
_fetch.py — download, verify and cache the Electron runtime.

Electron is ~100 MB per platform, far too large for a wheel, so the
Electron backend fetches it on first use, the way Playwright fetches its
browsers. Users of the default Chrome backend never download anything.

* One pinned version (`ELECTRON_VERSION`) with its official SHA-256 per
  platform (`_SHA256`), embedded here rather than fetched next to the
  archive, so a tampered download cannot come with a matching checksum.
* Cached per user (`cache_dir()`), extracted into a temporary directory
  and renamed into place, so an interrupted download never leaves a
  half-extracted runtime that looks installed.
* `WBB_ELECTRON_PATH` points at an existing Electron binary instead
  (offline machines, CI images, a system install); `WBB_CACHE_DIR`
  moves the cache.
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)

ELECTRON_VERSION = "45.5.0"

#: Official SHA256SUMS of the v45.5.0 release archives.
_SHA256 = {
    "darwin-arm64": "00d345b061064de7e6e2c02bec7ffa1adb7ef488fe4b673bd8ad3e059a182245",
    "darwin-x64": "9ce4b0e25ce95e743b2d8f04ebfbfd76027060ff8b47829de22334fbdbdd4cc4",
    "linux-arm64": "f2bd21b4167dbf0d27968347127afa6703161fdb513b1f3c61da5de9289cac0a",
    "linux-x64": "36b44cd0c3d355ee74557bea2353e4539f96e1a09733a52a052bd093134a6142",
    "win32-arm64": "5b00f9a9fb4dff9ce448b7ff33eae14af9318b3207f7a66170254cd541becd48",
    "win32-x64": "20155c8b8aa5b1f575f3757bdf21490e0bac2f19a65a26ce9ba99bcf9f2c69bd",
}

_URL = "https://github.com/electron/electron/releases/download/v{version}/electron-v{version}-{target}.zip"

#: Path of the executable inside the extracted archive, per OS.
_BINARY = {
    "linux": "electron",
    "win32": "electron.exe",
    "darwin": "Electron.app/Contents/MacOS/Electron",
}

_ARCH = {
    "x86_64": "x64", "amd64": "x64", "x64": "x64",
    "aarch64": "arm64", "arm64": "arm64",
}

_CHUNK = 1 << 20


class ElectronUnavailable(RuntimeError):
    """Electron could not be found or downloaded for this machine."""


def target(sys_platform: str = sys.platform, machine: str | None = None) -> str:
    """Electron's name for this OS/architecture, e.g. 'linux-x64'."""
    machine = (machine or platform.machine()).lower()
    os_name = next((k for k in _BINARY if sys_platform.startswith(k)), None)
    arch = _ARCH.get(machine)
    if os_name is None or arch is None:
        raise ElectronUnavailable(
            f"no Electron build for {sys_platform}/{machine}; set WBB_ELECTRON_PATH "
            "to an Electron binary, or use backend='chrome'"
        )
    return f"{os_name}-{arch}"


def cache_dir() -> Path:
    """Where downloaded runtimes live (one subdirectory per version)."""
    if env := os.environ.get("WBB_CACHE_DIR"):
        return Path(env) / "electron"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "wbb" / "Cache" / "electron"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "wbb" / "electron"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wbb" / "electron"


def _install_dir(version: str, tgt: str) -> Path:
    return cache_dir() / f"{version}-{tgt}"


def installed_binary(version: str = ELECTRON_VERSION) -> Path | None:
    """The Electron executable to use, if one is available without downloading."""
    if env := os.environ.get("WBB_ELECTRON_PATH"):
        path = Path(env)
        if not path.exists():
            raise ElectronUnavailable(f"WBB_ELECTRON_PATH={env} does not exist")
        return path
    tgt = target()
    binary = _install_dir(version, tgt) / _BINARY[tgt.split("-")[0]]
    return binary if binary.exists() else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    log.warning("Downloading Electron for the wbb Electron backend (one time): %s", url)
    with urllib.request.urlopen(url) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        next_report = 0.0
        while chunk := resp.read(_CHUNK):
            out.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                log.info("Electron download: %d%%", int(100 * done / total))
                next_report += 0.25


def _extract(archive: Path, dest: Path, os_name: str) -> None:
    if os_name == "darwin":
        # The macOS app bundle contains symlinks, which zipfile flattens
        # into plain files; ditto (part of macOS) restores them.
        subprocess.run(["/usr/bin/ditto", "-x", "-k", str(archive), str(dest)], check=True)
        return
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
        if os_name != "win32":
            # zipfile drops permission bits; restore them from the archive.
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    (dest / info.filename).chmod(mode)


def ensure_electron(version: str = ELECTRON_VERSION) -> Path:
    """Return the Electron executable, downloading and verifying it if needed."""
    found = installed_binary(version)
    if found is not None:
        return found
    if version != ELECTRON_VERSION:
        raise ElectronUnavailable(f"only Electron {ELECTRON_VERSION} has a known checksum")
    tgt = target()
    os_name = tgt.split("-")[0]
    final = _install_dir(version, tgt)
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".download-") as tmp:
        archive = Path(tmp) / "electron.zip"
        url = _URL.format(version=version, target=tgt)
        try:
            _download(url, archive)
        except OSError as exc:
            raise ElectronUnavailable(
                f"could not download Electron from {url}: {exc}. Set WBB_ELECTRON_PATH "
                "to an Electron binary, or use backend='chrome'"
            ) from exc
        digest = _sha256(archive)
        if digest != _SHA256[tgt]:
            raise ElectronUnavailable(
                f"Electron download failed verification (sha256 {digest}, expected "
                f"{_SHA256[tgt]}); nothing was installed"
            )
        staging = Path(tmp) / "extracted"
        staging.mkdir()
        _extract(archive, staging, os_name)
        try:
            staging.rename(final)
        except OSError:
            # Another process finished first; theirs is as good as ours.
            if not final.exists():
                raise
    binary = final / _BINARY[os_name]
    if not binary.exists():
        shutil.rmtree(final, ignore_errors=True)
        raise ElectronUnavailable(f"Electron archive did not contain {binary.name}")
    log.warning("Electron %s installed in %s", version, final)
    return binary
