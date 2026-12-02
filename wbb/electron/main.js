// wbb Electron backend: render one page offscreen and hand its frames to Python.
//
// Started by wbb.browser.BrowserBridge(backend="electron"), never by hand.
// Configuration arrives as one JSON command-line argument (--wbb-config=...).
//
// Frames: every `paint` event's bitmap (BGRA, premultiplied alpha) is
// written into a free slot of a ring file that Python has memory-mapped,
// then announced over a loopback socket as "F <ring> <slot> <width> <height>"
// (<ring> counts ring files; it changes when Python swaps in a bigger one).
// Python answers "A <slot>" once it has copied the slot out. With no free
// slot the newest frame is kept and written as soon as one frees up, so the
// ring never holds stale frames and Python is never more than `slots`
// frames behind.
//
// Commands from Python, one per line:
//   A <ring> <slot>                slot is free again (ignored for an old ring)
//   V <width> <height> <zoom>      resize the window (pixels) and set the zoom
//   R <ring> <slotBytes> <path>    use this ring file from now on (all slots free)
//   P 1 | P 0                      pause / resume painting
//
// Page control (navigate, eval, input, headers) does not come through here:
// Python drives the page over the DevTools protocol, exactly as for Chrome.
'use strict';

const { app, BrowserWindow } = require('electron');
const fs = require('fs');
const net = require('net');

const PREFIX = '--wbb-config=';
const arg = process.argv.find((a) => a.startsWith(PREFIX));
if (!arg) {
  console.error('wbb: missing ' + PREFIX);
  process.exit(2);
}
const cfg = JSON.parse(arg.slice(PREFIX.length));

if (!cfg.gpu) app.disableHardwareAcceleration();
// Keep running with no visible window; quit when Python disconnects.
app.on('window-all-closed', () => {});

app.whenReady().then(() => {
  const win = new BrowserWindow({
    width: cfg.width,
    height: cfg.height,
    show: false,
    frame: false,
    transparent: cfg.transparent,
    backgroundColor: cfg.transparent ? '#00000000' : '#ffffffff',
    enableLargerThanScreen: true,
    webPreferences: {
      offscreen: true,
      backgroundThrottling: false,
      zoomFactor: cfg.zoom,
    },
  });
  const wc = win.webContents;
  let zoom = cfg.zoom;
  // A BrowserWindow is clamped to the screen at creation; setSize after
  // creation (with enableLargerThanScreen) gives the exact size.
  win.setSize(cfg.width, cfg.height);
  wc.setFrameRate(cfg.fps);
  // Zoom is remembered per origin; re-apply it on every navigation.
  wc.on('did-start-navigation', () => wc.setZoomFactor(zoom));
  wc.on('did-finish-load', () => wc.setZoomFactor(zoom));

  let ring = fs.openSync(cfg.ring, 'r+');
  let ringId = 0;
  let slotBytes = cfg.slotBytes;
  let free = [];
  for (let i = 0; i < cfg.slots; i++) free.push(i);
  let pending = null;
  let sock = null;

  function send(image) {
    const size = image.getSize();
    const bytes = size.width * size.height * 4;
    if (bytes > slotBytes || bytes === 0) return; // resize in progress
    const slot = free.shift();
    const bmp = image.toBitmap();
    fs.writeSync(ring, bmp, 0, bmp.length, slot * slotBytes);
    sock.write(`F ${ringId} ${slot} ${size.width} ${size.height}\n`);
  }

  wc.on('paint', (event, dirty, image) => {
    if (sock === null) return;
    if (free.length === 0) {
      pending = image; // newest wins
      return;
    }
    send(image);
  });

  sock = net.connect(cfg.port, '127.0.0.1');
  sock.setNoDelay(true);
  let buffered = '';
  sock.on('data', (data) => {
    buffered += data.toString();
    let nl;
    while ((nl = buffered.indexOf('\n')) >= 0) {
      const parts = buffered.slice(0, nl).split(' ');
      buffered = buffered.slice(nl + 1);
      if (parts[0] === 'A') {
        if (Number(parts[1]) !== ringId) continue;
        free.push(Number(parts[2]));
        if (pending !== null) {
          const image = pending;
          pending = null;
          send(image);
        }
      } else if (parts[0] === 'V') {
        zoom = Number(parts[3]);
        win.setSize(Number(parts[1]), Number(parts[2]));
        wc.setZoomFactor(zoom);
        wc.invalidate();
      } else if (parts[0] === 'R') {
        fs.closeSync(ring);
        ringId = Number(parts[1]);
        slotBytes = Number(parts[2]);
        ring = fs.openSync(parts.slice(3).join(' '), 'r+');
        free = [];
        for (let i = 0; i < cfg.slots; i++) free.push(i);
        if (pending !== null) {
          const image = pending;
          pending = null;
          send(image);
        }
      } else if (parts[0] === 'P') {
        if (parts[1] === '1') wc.stopPainting();
        else {
          wc.startPainting();
          wc.invalidate();
        }
      }
    }
  });
  sock.on('close', () => app.exit(0));
  sock.on('error', () => app.exit(1));

  win.loadURL('about:blank');
});
