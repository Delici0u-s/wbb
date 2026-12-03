"""
_fetch.py: download, verify and cache the Electron runtime.

Electron's builds (~120 MB zipped per platform) are over PyPI's 100 MB file
limit, so wbb fetches it on demand, the way Playwright fetches its browsers:
`python -m wbb.electron install`, or on first use with backend="electron".
The default backend="auto" downloads it only when there is no Chrome.

* One pinned version (`ELECTRON_VERSION`) with its official SHA-256 per
  platform (`_SHA256`), embedded here rather than fetched next to the
  archive, so a tampered download cannot come with a matching checksum.
* Cached per user (`cache_dir()`), extracted into a temporary directory
  and renamed into place, so an interrupted download never leaves a
  half-extracted runtime that looks installed.
* `WBB_ELECTRON_PATH` points at an existing Electron binary instead
  (offline machines, CI images, a system install); `WBB_CACHE_DIR`
  moves the cache.
* `ELECTRON_MIRROR` (and `ELECTRON_CUSTOM_DIR`), the variables Electron's
  own installer reads, download from a mirror instead of GitHub. The
  checksum is checked all the same. Proxies come from the usual
  HTTPS_PROXY / NO_PROXY variables.
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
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

#: Where releases are downloaded from, and how a mirror is configured
#: (same variables and layout as Electron's own installer, @electron/get).
_DEFAULT_MIRROR = "https://github.com/electron/electron/releases/download/"
_MIRROR_ENV = "ELECTRON_MIRROR"
_CUSTOM_DIR_ENV = "ELECTRON_CUSTOM_DIR"
_DEFAULT_CUSTOM_DIR = "v{version}"
_ARCHIVE = "electron-v{version}-{target}.zip"

#: Seconds without data before a download attempt gives up.
_DOWNLOAD_TIMEOUT = 60.0
#: Download attempts, and the pause before attempt n+1 (n seconds times this).
_DOWNLOAD_ATTEMPTS = 3
_RETRY_BACKOFF = 2.0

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


def supported() -> bool:
    """Whether Electron has a build for this OS and CPU."""
    try:
        target()
    except ElectronUnavailable:
        return False
    return True


def download_url(version: str = ELECTRON_VERSION, tgt: str | None = None) -> str:
    """The archive's URL, honouring ELECTRON_MIRROR / ELECTRON_CUSTOM_DIR."""
    mirror = os.environ.get(_MIRROR_ENV) or _DEFAULT_MIRROR
    custom = os.environ.get(_CUSTOM_DIR_ENV) or _DEFAULT_CUSTOM_DIR
    # @electron/get writes the placeholder as {{ version }}.
    folder = custom.replace("{{ version }}", "{version}").format(version=version)
    name = _ARCHIVE.format(version=version, target=tgt or target())
    return f"{mirror.rstrip('/')}/{folder.strip('/')}/{name}"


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


def _ssl_contexts() -> list[ssl.SSLContext]:
    """The system's CA store, then certifi's if installed: some Python
    builds (python.org's macOS installer) ship without usable CA certs."""
    contexts = [ssl.create_default_context()]
    try:
        import certifi
    except ImportError:
        return contexts
    contexts.append(ssl.create_default_context(cafile=certifi.where()))
    return contexts


def _is_cert_error(exc: BaseException) -> bool:
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, ssl.SSLCertVerificationError)


def _download(url: str, dest: Path) -> None:
    log.warning("Downloading Electron for the wbb Electron backend (one time): %s", url)
    contexts = _ssl_contexts()
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        for i, ctx in enumerate(contexts):
            try:
                _download_once(url, dest, ctx)
                return
            except urllib.error.HTTPError as exc:
                if exc.code < 500:  # 404 etc.: retrying will not help
                    raise
                error: OSError = exc
                break
            except OSError as exc:
                error = exc
                if _is_cert_error(exc) and i + 1 < len(contexts):
                    continue  # try the next certificate store
                break
        if attempt < _DOWNLOAD_ATTEMPTS:
            log.warning("Electron download failed (%s); retrying", error)
            time.sleep(attempt * _RETRY_BACKOFF)
    raise error


def _download_once(url: str, dest: Path, ctx: ssl.SSLContext) -> None:
    with (
        urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT, context=ctx) as resp,
        dest.open("wb") as out,
    ):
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
    try:
        final.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ElectronUnavailable(
            f"cannot create the Electron cache {final.parent}: {exc}. Set "
            "WBB_CACHE_DIR to a writable directory"
        ) from exc
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".download-") as tmp:
        archive = Path(tmp) / "electron.zip"
        url = download_url(version, tgt)
        try:
            _download(url, archive)
        except OSError as exc:
            hint = (
                " (no trusted CA certificates: `pip install certifi`, or run the "
                "'Install Certificates' command that came with this Python)"
                if _is_cert_error(exc)
                else ""
            )
            raise ElectronUnavailable(
                f"could not download Electron from {url}: {exc}{hint}. Set "
                f"{_MIRROR_ENV} to use a mirror, WBB_ELECTRON_PATH to use an "
                "Electron binary you have, or backend='chrome'"
            ) from exc
        digest = _sha256(archive)
        if digest != _SHA256[tgt]:
            raise ElectronUnavailable(
                f"Electron download failed verification (sha256 {digest}, expected "
                f"{_SHA256[tgt]}); nothing was installed"
            )
        staging = Path(tmp) / "extracted"
        try:
            staging.mkdir()
            _extract(archive, staging, os_name)
        except (OSError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
            raise ElectronUnavailable(
                f"could not unpack Electron into {final.parent}: {exc}. Free some "
                "disk space or set WBB_CACHE_DIR to another directory"
            ) from exc
        if not (staging / _BINARY[os_name]).exists():
            raise ElectronUnavailable(f"Electron archive did not contain {_BINARY[os_name]}")
        binary = final / _BINARY[os_name]
        if final.exists() and not binary.exists():
            # Left without its binary (an interrupted install, a manual
            # delete). A finished install always has it: rename is atomic.
            shutil.rmtree(final, ignore_errors=True)
        try:
            staging.rename(final)
        except OSError as exc:
            # Another process finished first; theirs is as good as ours.
            if not binary.exists():
                raise ElectronUnavailable(f"could not install Electron in {final}: {exc}") from exc
    log.warning("Electron %s installed in %s", version, final)
    return binary
