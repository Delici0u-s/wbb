#!/usr/bin/env python3
"""
bench_pipeline.py — end-to-end frame-rate benchmark for wbb.

Runs a real BrowserBridge on a generated test page and reports what a user
would see: frames committed to the FrameBuffer, frames a DisplayClient
actually presented, how often an older frame landed on top of a newer one,
how long the asyncio loop stalled, and how much CPU Chrome and Python used.

The page draws its own frame counter into the pixels as a row of black and
white blocks (large enough to survive JPEG), so frame order is checked on
the decoded pixels rather than trusted.

Content kinds
-------------
overlay  transparent page with translucent, soft-edged shapes; the
         realistic case for an alpha overlay (use with png).
busy     opaque, full-screen, everything moving: smooth upscaled noise
         drifting over a gradient, compressing about like video
         (use with jpeg; PNG of a full-screen moving picture is slow in
         Chrome itself).

Display modes
-------------
none     bridge only.
inproc   DisplayClient on the bridge's own asyncio loop (the common setup).
xproc    DisplayClient in a second process attached to the buffer by name.

Options the installed wbb does not support are skipped and recorded, so the
same script measures an older checkout for a baseline.

Comparing code versions
-----------------------
`--wbb PATH` imports wbb from PATH instead of this checkout, e.g. a
`git worktree` of an older commit, so a baseline and the current code are
measured by the same benchmark on the same page.

Usage
-----
    python benchmarks/bench_pipeline.py --out before.jsonl
    python benchmarks/bench_pipeline.py --bridge gpu=on --bridge screencast_frames_in_flight=6 --out after.jsonl
    python benchmarks/bench_pipeline.py --compare before.jsonl after.jsonl
    python benchmarks/bench_pipeline.py --display 'position=[3266,0]'   # place the window
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _wbb_path_from_argv(argv: list[str]) -> Path:
    # Read before `import wbb` below, which is why argparse cannot do it.
    for i, arg in enumerate(argv):
        if arg == "--wbb" and i + 1 < len(argv):
            return Path(argv[i + 1]).resolve()
        if arg.startswith("--wbb="):
            return Path(arg.split("=", 1)[1]).resolve()
    return ROOT


WBB_PATH = _wbb_path_from_argv(sys.argv)
sys.path.insert(0, str(WBB_PATH))

from wbb import BrowserBridge, FrameBuffer

try:
    import psutil
except ImportError:  # CPU columns are left empty without it
    psutil = None

#: Frame-counter strip drawn by the page: BITS blocks of BLOCK px, top-left.
COUNTER_BITS = 20
COUNTER_BLOCK = 16
#: busy content: a NOISE x NOISE random tile drawn SCALE times enlarged.
BUSY_NOISE_SIZE = 128
BUSY_NOISE_SCALE = 8

DEFAULT_SIZES = "1280x720,2560x1440"
DEFAULT_CASES = "jpeg:busy,png:overlay"
DEFAULT_DISPLAYS = "none,inproc,xproc"
DEFAULT_SECONDS = 5.0
DEFAULT_WARMUP = 2.0
#: Interval of the loop-lag probe. Lag is (actual wake - requested wake).
LAG_PROBE_S = 0.001


# ---------------------------------------------------------------------------
# Test page
# ---------------------------------------------------------------------------

PAGE = """<!doctype html><html><head><style>
html,body{margin:0;overflow:hidden;background:%(bg)s}
canvas{display:block}</style></head><body><canvas id=c></canvas><script>
const BITS=%(bits)d, BLOCK=%(block)d, KIND=%(kind)r, NOISE=%(noise)d, SCALE=%(scale)d;
const c=document.getElementById('c'), x=c.getContext('2d');
c.width=innerWidth; c.height=innerHeight;
let noise=null;
if (KIND==='busy') {
  noise=document.createElement('canvas'); noise.width=noise.height=NOISE;
  const n=noise.getContext('2d'), d=n.createImageData(NOISE,NOISE);
  for (let i=0;i<d.data.length;i++) d.data[i]=(Math.random()*255)|0;
  for (let i=3;i<d.data.length;i+=4) d.data[i]=255;
  n.putImageData(d,0,0);
}
let t=0; window.__raf=0;
function frame(){
  t++; window.__raf++;
  const W=c.width, H=c.height;
  x.clearRect(0,0,W,H);
  if (KIND==='busy') {
    const g=x.createLinearGradient(0,0,W,H);
    g.addColorStop(0,`hsl(${t%%360},70%%,40%%)`); g.addColorStop(1,`hsl(${(t+180)%%360},70%%,40%%)`);
    x.globalAlpha=1; x.fillStyle=g; x.fillRect(0,0,W,H);
    x.globalAlpha=0.6; x.imageSmoothingEnabled=true;
    const tile=NOISE*SCALE, ox=(t*3)%%tile, oy=(t*2)%%tile;
    for (let yy=-oy; yy<H; yy+=tile) for (let xx=-ox; xx<W; xx+=tile) x.drawImage(noise,xx,yy,tile,tile);
    x.globalAlpha=1;
  } else {
    for (let i=0;i<24;i++){
      x.shadowColor='rgba(0,0,0,0.5)'; x.shadowBlur=30;
      x.fillStyle=`hsla(${(i*15+t)%%360},80%%,55%%,${0.35+0.6*(i%%2)})`;
      const r=Math.min(W,H)*(0.04+i*0.004);
      x.beginPath(); x.arc(W/2+Math.cos(t/40+i)*W*0.35, H/2+Math.sin(t/50+i)*H*0.3, r, 0, 7); x.fill();
    }
    x.shadowBlur=0;
  }
  for (let b=0;b<BITS;b++){
    x.fillStyle=((t>>b)&1)?'#fff':'#000';
    x.fillRect(b*BLOCK,0,BLOCK,BLOCK);
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script></body></html>"""


def write_page(kind: str, directory: Path) -> str:
    bg = "transparent" if kind == "overlay" else "#000"
    path = directory / f"bench_{kind}.html"
    path.write_text(PAGE % {
        "bg": bg, "bits": COUNTER_BITS, "block": COUNTER_BLOCK, "kind": kind,
        "noise": BUSY_NOISE_SIZE, "scale": BUSY_NOISE_SCALE,
    })
    return path.resolve().as_uri()


def read_counter(rgba: np.ndarray, scale: float = 1.0) -> int:
    """Decode the page's frame counter from the block strip (frame at `scale`)."""
    block = COUNTER_BLOCK * scale
    row = int(block / 2)
    cols = [int(block * (i + 0.5)) for i in range(COUNTER_BITS)]
    centres = rgba[row, cols, :3].astype(np.int32)
    bits = centres.mean(axis=1) > 127
    return int(sum(1 << i for i, b in enumerate(bits) if b))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def accepted_kwargs(cls: type, wanted: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    params = inspect.signature(cls).parameters
    ok = {k: v for k, v in wanted.items() if k in params}
    return ok, sorted(set(wanted) - set(ok))


def parse_value(text: str) -> Any:
    """JSON value; lists become tuples (e.g. `position=[100,200]`)."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    return tuple(value) if isinstance(value, list) else value


def parse_kv(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = parse_value(value)
    return out


def proc_tree_cpu(pid: int | None) -> float:
    if psutil is None or pid is None:
        return 0.0
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0.0
    total = 0.0
    for p in procs:
        try:
            t = p.cpu_times()
            total += t.user + t.system
        except psutil.Error:
            pass
    return total


def self_cpu() -> float:
    t = os.times()
    return t.user + t.system


def browser_pid(br: BrowserBridge) -> int | None:
    pid = getattr(br, "browser_pid", None)
    if pid is not None:
        return int(pid)
    proc = getattr(br, "_proc", None)  # releases before browser_pid existed
    return proc.pid if proc is not None else None


class PresentCounter:
    """Counts frames a DisplayClient presented.

    Uses DisplayClient.frames_presented when this wbb has it; older
    releases are measured by wrapping the window's push_frame.
    """

    def __init__(self, display: Any) -> None:
        self._display = display
        self._wrapped = 0
        if not hasattr(display, "frames_presented"):
            from wbb.display import _window

            original = _window.SDLWindow.push_frame
            counter = self

            def push(win: Any, arr: np.ndarray) -> bool:
                counter._wrapped += 1
                return original(win, arr)

            _window.SDLWindow.push_frame = push  # type: ignore[method-assign]

    @property
    def count(self) -> int:
        n = getattr(self._display, "frames_presented", None)
        return int(n) if n is not None else self._wrapped


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


async def lag_probe(samples: list[float], stop: asyncio.Event) -> None:
    while not stop.is_set():
        t = time.perf_counter()
        await asyncio.sleep(LAG_PROBE_S)
        samples.append(time.perf_counter() - t - LAG_PROBE_S)


async def order_monitor(
    buf: FrameBuffer, stats: dict[str, int], stop: asyncio.Event, scale: float
) -> None:
    """Read the counter of each new frame; count regressions."""
    last_fid = -1
    last_counter = -1
    while not stop.is_set():
        frame = await buf.next_frame(timeout=0.2)
        if frame.frame_id in (0, last_fid):
            continue
        last_fid = frame.frame_id
        counter = read_counter(frame.data, scale)
        del frame
        stats["checked"] += 1
        if counter < last_counter:
            stats["regressions"] += 1
        last_counter = max(last_counter, counter)


def viewer_main(args: argparse.Namespace) -> None:
    """Child process for --display xproc: attach, show, report as JSON."""
    from wbb.display import DisplayClient

    w, h = (int(v) for v in args.viewer_size.split("x"))
    ww, wh = (int(v) for v in args.viewer_window.split("x"))
    buf = FrameBuffer(args.viewer_name, w, h, attach=True)
    defaults: dict[str, Any] = {
        "alpha": args.viewer_alpha, "max_fps": 0, "window_size": (ww, wh), "borderless": True,
    }
    if args.viewer_scale != 1.0:
        defaults["scale"] = args.viewer_scale
    kwargs, _ = accepted_kwargs(DisplayClient, {**defaults, **parse_kv(args.display)})
    display = DisplayClient(buf, **kwargs)
    counter = PresentCounter(display)

    async def run() -> dict[str, float]:
        task = asyncio.create_task(display.run_async())
        await asyncio.sleep(args.warmup)
        n0, c0, t0 = counter.count, self_cpu(), time.monotonic()
        await asyncio.sleep(args.seconds)
        dt = time.monotonic() - t0
        result = {"fps_shown": (counter.count - n0) / dt, "display_cores": (self_cpu() - c0) / dt}
        display.stop()
        await task
        return result

    result = asyncio.run(run())
    buf.close()
    print(json.dumps(result), flush=True)


async def run_case(
    args: argparse.Namespace, size: tuple[int, int], fmt: str, kind: str, display_mode: str,
    page_dir: Path,
) -> dict[str, Any]:
    w, h = size
    alpha = fmt == "png" and kind == "overlay"
    name = f"wbbbench_{uuid.uuid4().hex[:10]}"
    bridge_kwargs, skipped = accepted_kwargs(BrowserBridge, {
        "width": w, "height": h, "screencast_format": fmt, "transparent_background": alpha,
        "screencast_max_fps": 0, **parse_kv(args.bridge),
    })
    # capture_scale: the buffer holds the smaller frames and the display
    # scales them back up to the page size.
    capture_scale = float(bridge_kwargs.get("capture_scale", 1.0))
    size_for = getattr(BrowserBridge, "capture_size_for", None)
    bw, bh = size_for(w, h, capture_scale) if size_for else (w, h)
    display_defaults: dict[str, Any] = {
        "alpha": alpha, "max_fps": 0, "window_size": (w, h), "borderless": True,
    }
    if capture_scale != 1.0:
        display_defaults["scale"] = 1 / capture_scale
    buf = FrameBuffer(name, bw, bh)
    br = BrowserBridge(buf, **bridge_kwargs)
    await br.start()
    await br.navigate(write_page(kind, page_dir))

    display = None
    counter = None
    display_task = None
    viewer = None
    display_skipped: list[str] = []
    if display_mode == "inproc":
        from wbb.display import DisplayClient

        dkwargs, display_skipped = accepted_kwargs(DisplayClient, {
            **display_defaults, **parse_kv(args.display),
        })
        display = DisplayClient(buf, **dkwargs)
        counter = PresentCounter(display)
        display_task = asyncio.create_task(display.run_async())
    elif display_mode == "xproc":
        await buf.next_frame(timeout=10)
        cmd = [sys.executable, __file__, "--wbb", str(WBB_PATH), "--role", "viewer", "--viewer-name", name,
               "--viewer-size", f"{bw}x{bh}", "--viewer-window", f"{w}x{h}",
               "--viewer-scale", str(display_defaults.get("scale", 1.0)),
               "--seconds", str(args.seconds),
               "--warmup", str(args.warmup)]
        if alpha:
            cmd.append("--viewer-alpha")
        for item in args.display:
            cmd += ["--display", item]
        viewer = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE)

    await asyncio.sleep(args.warmup)

    stop = asyncio.Event()
    lags: list[float] = []
    order = {"checked": 0, "regressions": 0}
    probes = [asyncio.create_task(lag_probe(lags, stop)),
              asyncio.create_task(order_monitor(buf, order, stop, capture_scale))]

    pid = browser_pid(br)
    f0 = buf.read().frame_id
    n0 = counter.count if counter else 0
    chrome0, py0, t0 = proc_tree_cpu(pid), self_cpu(), time.monotonic()
    raf0 = await br.eval("window.__raf")
    await asyncio.sleep(args.seconds)
    raf1 = await br.eval("window.__raf")
    dt = time.monotonic() - t0
    f1 = buf.read().frame_id
    chrome_cores = (proc_tree_cpu(pid) - chrome0) / dt
    py_cores = (self_cpu() - py0) / dt
    fps_shown = (counter.count - n0) / dt if counter else None
    stop.set()
    await asyncio.gather(*probes, return_exceptions=True)

    display_cores = None
    if display is not None and display_task is not None:
        display.stop()
        await display_task
    if viewer is not None:
        out, _ = await viewer.communicate()
        lines = [ln for ln in out.decode().splitlines() if ln.startswith("{")]
        if lines:
            vres = json.loads(lines[-1])
            fps_shown = vres["fps_shown"]
            display_cores = vres["display_cores"]

    gpu_renderer = getattr(br, "gpu_renderer", None)
    backend = getattr(br, "backend", "chrome")  # wbb before backend= existed: Chrome
    await br.stop()
    buf.close()
    buf.unlink()

    lags.sort()

    def pick(q: float) -> float | None:
        if not lags:
            return None
        return round(lags[min(len(lags) - 1, int(len(lags) * q))] * 1e3, 2)

    return {
        "label": args.label,
        "wbb_path": str(WBB_PATH),
        "size": f"{w}x{h}",
        "format": fmt,
        "content": kind,
        "display": display_mode,
        "fps_written": round((f1 - f0) / dt, 1),
        "fps_shown": None if fps_shown is None else round(fps_shown, 1),
        "page_raf_hz": round((raf1 - raf0) / dt, 1),
        "order_checked": order["checked"],
        "order_regressions": order["regressions"],
        "loop_lag_p50_ms": pick(0.5),
        "loop_lag_p95_ms": pick(0.95),
        "loop_lag_max_ms": None if not lags else round(lags[-1] * 1e3, 2),
        "chrome_cores": round(chrome_cores, 2),
        "python_cores": round(py_cores, 2),
        "display_cores": None if display_cores is None else round(display_cores, 2),
        "backend": backend,
        "gpu_renderer": gpu_renderer,
        "bridge_options": parse_kv(args.bridge),
        "display_options": parse_kv(args.display),
        "skipped_options": skipped + display_skipped,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

COLUMNS = [
    ("size", 9), ("format", 4), ("content", 7), ("display", 6), ("fps_written", 7),
    ("fps_shown", 7), ("page_raf_hz", 6), ("order_regressions", 5), ("loop_lag_p95_ms", 7),
    ("chrome_cores", 6), ("python_cores", 6),
]
HEADERS = {"fps_written": "written", "fps_shown": "shown", "page_raf_hz": "rAF",
           "order_regressions": "stale", "loop_lag_p95_ms": "lag p95", "chrome_cores": "chrome",
           "python_cores": "python", "format": "fmt"}


def print_row(row: dict[str, Any] | None) -> None:
    cells = []
    for key, width in COLUMNS:
        value = HEADERS.get(key, key) if row is None else row.get(key)
        cells.append(f"{'-' if value is None else value!s:>{width}}")
    print("  ".join(cells), flush=True)


def compare(before_path: str, after_path: str) -> None:
    key = ("size", "format", "content", "display")

    def load(path: str) -> dict[tuple[Any, ...], dict[str, Any]]:
        rows = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[tuple(r[k] for k in key)] = r
        return rows

    before, after = load(before_path), load(after_path)
    metrics = ["fps_written", "fps_shown", "order_regressions", "loop_lag_p95_ms",
               "chrome_cores", "python_cores"]
    print(f"{'case':38s}" + "".join(f"{m:>24s}" for m in metrics))
    for k in sorted(set(before) & set(after)):
        cells = []
        for m in metrics:
            a, b = before[k].get(m), after[k].get(m)
            cells.append(f"{'-' if a is None else a!s:>11s} -> {'-' if b is None else b!s:<9s}")
        print(f"{' '.join(map(str, k)):38s}" + "".join(f"{c:>24s}" for c in cells))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default=DEFAULT_SIZES, help="comma list of WxH")
    ap.add_argument("--cases", default=DEFAULT_CASES, help="comma list of format:content")
    ap.add_argument("--displays", default=DEFAULT_DISPLAYS, help="comma list of none,inproc,xproc")
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    ap.add_argument("--warmup", type=float, default=DEFAULT_WARMUP)
    ap.add_argument("--bridge", action="append", default=[], metavar="KEY=VALUE",
                    help="extra BrowserBridge keyword (JSON value), repeatable")
    ap.add_argument("--display", action="append", default=[], metavar="KEY=VALUE",
                    help="extra DisplayClient keyword (JSON value), repeatable")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", help="append one JSON line per run to this file")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--wbb", metavar="PATH", help="import wbb from PATH (default: this checkout)")
    ap.add_argument("--role", default="main", help=argparse.SUPPRESS)
    ap.add_argument("--viewer-name", help=argparse.SUPPRESS)
    ap.add_argument("--viewer-size", help=argparse.SUPPRESS)
    ap.add_argument("--viewer-alpha", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--viewer-window", help=argparse.SUPPRESS)
    ap.add_argument("--viewer-scale", type=float, default=1.0, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
        return
    if args.role == "viewer":
        viewer_main(args)
        return

    sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",")]
    cases = [tuple(c.split(":")) for c in args.cases.split(",")]
    displays = args.displays.split(",")
    print_row(None)
    with tempfile.TemporaryDirectory(prefix="wbbbench_") as tmp:
        for size in sizes:
            for fmt, kind in cases:
                for mode in displays:
                    row = asyncio.run(run_case(args, size, fmt, kind, mode, Path(tmp)))  # type: ignore[arg-type]
                    print_row(row)
                    if row["skipped_options"]:
                        print(f"    (not supported by this wbb: {', '.join(row['skipped_options'])})")
                    if args.out:
                        with open(args.out, "a") as fh:
                            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
