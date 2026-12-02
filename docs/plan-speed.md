# Plan: make wbb fast at large sizes

> [!NOTE]
> Rewritten 2026-11-25 after measuring, implementing the first round, and an
> independent review. Machine: 24 cores, RTX 4060 Ti, Chromium 158, KDE
> Wayland, main monitor 2560×1440 @ 180 Hz. All numbers are measured with
> `benchmarks/bench_pipeline.py` unless marked otherwise; single runs, so
> read them as ±10 %.

## Goal

As many frames per second as the machine allows, ideally matching a
high-refresh monitor (180–240 Hz), with transparency, at a reasonable CPU
cost. Small windows and static pages must not get worse.

## Status

Round 1 is implemented. Before → after (original 0.1.7 code vs. the new code
with `screencast_frames_in_flight=6`), frames shown on screen:

| case | 0.1.7 | now | notes |
|---|---|---|---|
| 1280×720 PNG alpha, display in the same process | 49.7 | **60.3** | loop lag p95 10.5 → 1.0 ms |
| 1280×720 any format, display in another process | 4 | **60** | cross-process wake fixed |
| 2560×1440 JPEG video-like page | 28.7 | **51.2** | |
| 2560×1440 PNG alpha, display in the same process | 14.3 | **40.9** | loop lag p95 42 → 4.9 ms |
| 2560×1440 PNG alpha, display in another process | 3.4 | **41.8** | |

Out-of-order frames: the old code wrote one in the 720p alpha run; the new
code drops them by design. Python CPU is lower than before in every 720p case;
at 1440p it is higher only because it handles 2–3× the frames. Raw results:
`benchmarks/results/{before,after,after_inflight6}.jsonl`; print them with
`python benchmarks/bench_pipeline.py --compare benchmarks/results/before.jsonl benchmarks/results/after_inflight6.jsonl`.

### What changed in round 1

1. **Frame ordering.** Chrome allows 3 frames in flight by default
   (`page_handler.cc:1664`, `max_frames_in_flight.value_or(3)`), not 1 as the
   old code assumed, so an older frame could land on top of a newer one. Frames
   now get a sequence number on arrival and a late one is dropped
   (`BrowserBridge.stale_frames_dropped`).
2. **fps cap.** With several frames in flight every ack computed the same delay,
   so `screencast_max_fps=30` delivered 41 fps. Each ack now reserves the next
   slot: 30.2 fps.
3. **Cross-process wake.** `next_frame()` waited on a `threading.Condition`,
   which other processes never see; an attached display only woke on its 0.25 s
   timeout (4 fps). The writer now bumps a sequence word in the metadata segment
   and readers block on it with a futex (Linux; polling elsewhere). `wbb/_wake.py`.
4. **Premultiply.** OpenCV `cvtColor(RGBA2mRGBA)` replaces the numpy version
   when installed (`wbb[fast-alpha]`): bit-identical over all 65 536
   value/alpha pairs, ~1 ms instead of ~25 ms at 1440p.
5. **Display off the loop.** Copy out of shared memory, filters and premultiply
   run on a worker thread; only the texture upload and present stay on the
   asyncio loop. `DisplayClient.frames_presented` counts frames.
6. **GPU.** `BrowserBridge(gpu="auto")` (default) launches Chrome with ANGLE over
   EGL on Linux, checks the WebGL renderer, and restarts with `--disable-gpu` if
   it got SwiftShader/llvmpipe or failed. `gpu_renderer` reports it.
7. **Frames in flight.** `screencast_frames_in_flight` sets CDP
   `maxFramesInFlight`; Chrome encodes in-flight frames in parallel.
8. **Decode off the loop and in parallel.** The frame's JSON is parsed on the
   decode thread (recognised by its method key without parsing). PNG decodes with
   OpenCV when installed (2× Pillow, releases the GIL). OpenCV's own thread pool
   is set to 1 thread: wbb already decodes one frame per thread, and OpenCV's
   spinning workers cost 1.5 cores for no extra fps.

```mermaid
flowchart LR
  A["Chrome: draw on GPU<br/>encode PNG/JPEG<br/>(N frames in parallel)"] --> B["websocket"]
  B --> C["loop: recognise frame,<br/>number it"]
  C --> D["worker threads: JSON parse,<br/>base64, decode"]
  D --> E["loop: drop if stale,<br/>FrameBuffer write, ack"]
  E -- "futex wake" --> F["display (any process)<br/>worker: copy + filters + premultiply"]
  F --> G["loop: SDL upload + present"]
  E -. "ack frees a slot" .-> A
```

## Hard limits set by Chrome

From Chromium 158 source and measurement:

| limit | value | where |
|---|---|---|
| frame production in headless | 60 Hz | `BeginFrameArgs::DefaultInterval()`; headless Ozone has no vsync provider |
| screencast capture rate | ≤ 100 fps at any size | `kDefaultMinCapturePeriod = 10 ms`, `devtools_video_consumer.cc:24` |
| frames in flight | default 3, settable | `page_handler.cc:1664` |
| a full in-flight window | frames are dropped, not queued | `page_handler.cc:1887` |
| PNG encode, 1440p overlay | ~58 fps at 8 in flight, ~5 Chrome cores | measured |
| PNG encode, 1440p full-screen video | ~4.5 fps | measured: PNG is the wrong format for video |

`--disable-frame-rate-limit` lifts the 60 Hz page rate but not the 100 fps
capture limit, makes the page render at ~3000 Hz (4–7 cores), and lowered the
screencast rate on heavy content. Not useful without a page-side frame cap.

So with the CDP screencast: **60 fps up to about 1080p in every mode, 40–50 fps
at 1440p, never more than 100.** Anything above that needs a different capture
path (Phase 5).

## Next phases

### Phase 1: frames in flight (decided)

`screencast_frames_in_flight=6` gives +16 fps (JPEG) and +17 fps (PNG) at 1440p
for ~1.5 more Chrome cores, and changes nothing at 720p (Chrome only sends what
the page draws). Decided 2026-11-25: it stays opt-in and the default stays
Chrome's 3, because CPU use is already high and should not grow by default.

### Phase 2: upload and present off the event loop (done)

Measured first: the vsync wait was the real blocker on a 60 Hz monitor
(`SDL_RenderPresent` 8–10 ms on the loop), then the copy into the texture
(1.3–1.9 ms) and SDL's upload on unlock (1.3–2 ms).
- The texture is locked on the loop and a worker thread writes the final
  pixels straight into its memory (copy out of shared memory, or premultiply
  from the filter output), saving a full-frame copy. Only unlock and present
  stay on the loop.
- `DisplayClient(vsync=False)` is the new default: compositors already sync
  windows, and the wait blocked the asyncio loop. `vsync=True` for X11 without
  a compositor if frames tear.
- Display alone at 2560×1440: 84 → 148 fps with alpha, 173 → 174 without;
  loop lag p95 10–13 ms → 1.7 ms.

### Phase 3: capture scale (done)

`BrowserBridge(capture_scale=0.5)` lays the page out at full size but captures
frames at half size (`maxWidth`/`maxHeight`; Chrome delivers exactly the
requested size, checked for odd sizes). Size the FrameBuffer with
`bridge.capture_size` (or `BrowserBridge.capture_size_for(...)`) and show it
with `DisplayClient(scale=2.0)`; SDL stretches it on the GPU with linear
filtering. Mouse events are in window pixels, which with
`scale = 1 / capture_scale` are page pixels.

Against 0.1.7, frames shown / Chrome cores / Python cores:

| case | 0.1.7 | capture_scale 0.5 |
|---|---|---|
| 1280×720 PNG alpha, same process | 49.7 / 2.35 / 1.17 | **60.1 / 0.86 / 0.29** |
| 2560×1440 JPEG video-like | 28.7 / 3.88 / 0.64 | **60.1 / 1.50 / 0.44** |
| 2560×1440 PNG alpha, same process | 14.3 / 3.26 / 1.34 | **60.0 / 1.87 / 0.85** |

The trade-off is sharpness: text is rendered at half resolution and upscaled.
Results: `benchmarks/results/after_phase23.jsonl` (defaults) and
`after_capture_scale_0.5.jsonl`. These runs had the window on a 60 Hz side
monitor with vsync off, so they are not capped by the monitor.

### Phase 4: transparency without PNG (opt-in)

JPEG frames plus alpha from rectangles the app supplies
(`set_opaque_regions(rects)`) or a cheap detection. Reaches JPEG speed with alpha;
soft edges become hard, which is why it is opt-in. Tested and rejected: an SVG
filter that puts an alpha matte below the page in the same JPEG (correct alpha,
but the frame is twice as tall, so no faster than PNG at 1440p).

### Phase 5: above 60 fps with an Electron backend (done)

`BrowserBridge(backend="electron")`. Decided 2026-11-25: worth it only if
installing stays "pip install and run"; an automatic, opt-in download of Electron
on first use (like Playwright's browsers) was accepted.

- **Control:** Electron is started with `--remote-debugging-port`, so the whole
  CDP layer (navigate, eval, input, headers, hooks, GPU check) is shared with
  Chrome. Input coordinates are page pixels in both.
- **Frames:** `wbb/electron/main.js` renders one offscreen window (zoom =
  `capture_scale`, so the page is laid out at full size) and writes each
  `paint` bitmap (BGRA, premultiplied) into a free slot of a ring file in
  `/dev/shm`; a loopback socket carries "frame ready" / "slot free" / commands.
  Python converts to straight RGBA (exact; OpenCV or numpy) and commits through
  the same stale-frame check as Chrome.
- **Runtime:** pinned Electron 45.5.0, SHA-256 per platform embedded in
  `wbb/electron/_fetch.py`, cached per user, `WBB_ELECTRON_PATH` override,
  `python -m wbb.electron install`. On Linux it runs with
  `--ozone-platform=headless`: no display connection, no window, no focus,
  and measured as fast as using the desktop's display.
- **Measured** (frames shown / Electron cores; window on a side monitor, vsync
  off): 1280×720 127–147 fps / 1.5; 2560×1440 page at `capture_scale=0.5`
  129–143 fps / 1.6. Results: `benchmarks/results/electron_*.jsonl`.
- **Limits:** at full 1440p, Electron's bitmap readback (`toBitmap`, ~9 ms on its
  main thread) caps it at ~42 fps (default Chrome: 24–35; Chrome with 6 frames
  in flight: 41–51). Delivery is bursty, which is
  why the ring defaults to 6 slots. 180 fps was reached in a bare probe without
  the Python side, so there may be headroom in how frames are announced.
- **Unverified locally:** macOS (archive extracted with `ditto`) and Windows
  (ring file in the temp directory); covered by the CI matrix below.

### Phase 5b: Electron by default when installed (done)

At the default 30 fps cap Electron uses about a third of Chrome's CPU (720p
JPEG: 0.26 vs 0.77 renderer cores; 1440p PNG with alpha: 0.84 vs 2.67, and
Chrome only reached 24.9 fps there; `benchmarks/results/backends_30fps.jsonl`),
so it is the better default wherever it runs. Decided 2026-12-02:

- `backend="auto"` (the default): Electron if installed; else Chrome, with a
  one-time tip on installing Electron (no surprise ~120 MB download); with no
  Chrome either, Electron is downloaded. If Electron fails to start, Chrome is
  used for the rest of the process and the reason is logged. `WBB_BACKEND`
  pins "auto" per environment.
- Works anywhere it can: launch failures carry the browser's own output and
  every missing Linux library (via `ldd`); no GPU retry for a missing library;
  launch timeout; `ELECTRON_RUN_AS_NODE` dropped from Electron's environment;
  ring space reserved up front, falling back from a full `/dev/shm` to the temp
  directory; `--disable-dev-shm-usage`; downloads with timeout, retries,
  `ELECTRON_MIRROR`, certifi fallback, and plain errors for unwritable caches.
- Without a GPU, Electron's plain software path (`--disable-gpu`) is the
  cheapest renderer measured (720p, 30 fps: 0.37–0.43 cores; Chrome 1.21–1.73)
  but its offscreen frames are always opaque (also with an explicitly
  transparent window background). Transparent pages use SwiftShader
  (`--use-angle=swiftshader`: alpha correct, 3.9–4.6 cores), so "auto" picks
  Chrome for them once Electron has found no GPU
  (`benchmarks/results/software_30fps.jsonl`).
- Pages never wait for a person on either backend: dialogs answered (Chrome
  over CDP; Electron `disableDialogs`, which otherwise crashed offscreen on
  `alert()`), `beforeunload` never blocks, Electron popups are invisible
  offscreen pages.
- `BrowserPool` reuses a bridge only for the same launch options (size aside),
  so a warm Electron is never handed to a `backend="chrome"` request.
- Pages see a plain Chrome user agent on both backends (Electron's
  `Electron/x` token and headless Chrome's `HeadlessChrome` both removed).
- Verified in a bare `python:3.12-slim` container as root: missing libraries
  are listed; with them installed Electron renders with no display; with a
  48 MB `/dev/shm` a 1440p ring moves to the temp directory.
- Not installed by `pip install wbb[all]`: no PyPI package carries Electron,
  its zips (~121 MB) are over PyPI's 100 MB file limit, and wheels can't run a
  download at install time. A companion `wbb-electron` package (xz, ~90 MB per
  platform) would fit, but was turned down on 2026-12-02 as not worth
  publishing ~540 MB per Electron update. Install stays
  `python -m wbb.electron install`, or the download on first use.
- CI (`.github/workflows/tests.yml`): Linux x64/arm64, macOS arm64, Windows
  x64/arm64, with Electron installed the way users do; ARM Linux has no Chrome,
  so it exercises "auto" picking Electron.

### Phase 6: hardware video decode (document only)

Chrome decodes video in software here. VA-API (`nvidia-vaapi-driver` on NVIDIA)
lowers Chrome's CPU but not the frame rate; driver-specific, so a README note.

## Rejected (measured)

| idea | result |
|---|---|
| polling `Page.captureScreenshot` | ~200 ms per call |
| headless-shell `HeadlessExperimental.beginFrame` with screenshots | serial readback + encode: 74 fps at 720p, 25 at 1440p |
| WebP screencast | Chrome encodes it at 12–20 fps at 1440p |
| faster PNG decoders as the main lever | once frames are pipelined, Chrome's encode is the limit; OpenCV is kept for CPU |
| GPU premultiply via SDL blend modes | OpenCV is already ~1 ms; blend modes fail on the software renderer some alpha windows use |
| `--disable-gpu-vsync` | no effect headless |

## Open questions

- Phase 4 (JPEG + alpha regions): still worth it? Capture scale and the Electron
  backend now cover most of what it was for.
- Electron backend: close the gap between ~145 fps and the 180–190 fps a bare
  probe reached.
- Electron's Chromium is pinned: bump `ELECTRON_VERSION` and `_SHA256` (from
  the release's SHASUMS256.txt) with every wbb release.
- `DisplayClient(window_size=...)` is documented as pinning the window size, but
  every frame resizes the window to the frame size (× `scale`). Worth a look.
