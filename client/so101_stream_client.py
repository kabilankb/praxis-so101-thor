"""Run praxis-1-oss demo/so101/so101_client.py with three patches.

The client file itself is not modified: it is loaded from $PRAXIS_DIR
(default ~/praxis-1-oss) and patched in memory.

1. MJPEG URL cameras. LeRobot's robot config needs width/height/fps on each
   camera, and its OpenCV camera then calls VideoCapture.set(), which an HTTP
   stream refuses even when it already has that size. For URL sources the patch
   checks the stream size instead of setting it, and opens the stream with 3 s
   timeouts instead of FFmpeg's 30 s.
2. Camera reconnects. A USB camera that drops off the bus (seen on a wrist
   camera behind chained hubs while the arm moves) made stock LeRobot kill its
   reader thread after 10 failed reads; the camera then reported "not
   connected", the whole robot did too, and the client exited and released the
   arm's torque. For URL and /dev/ cameras the patch keeps reopening the source
   until frames come back, and is_connected stays True meanwhile. The client
   sees old frames and waits ("no frame within 200 ms ... waiting for a new
   one"); after its FRAME_WAIT_S (6 s) it ends the session, not the client.
3. Dashboard badge. The page (--ui-port) gets a "Praxis-1 · SO-101 / Zero-shot"
   badge with the server's checkpoint and sampling settings, taken from the
   handshake of each session (the server has no endpoint to ask before that).
"""

import importlib.util
import logging
import os
import sys
import time
from pathlib import Path

import cv2
from lerobot.cameras.opencv import camera_opencv
from lerobot.utils.errors import DeviceNotConnectedError

log = logging.getLogger("so101_stream_client")
URL_PREFIXES = ("http://", "https://", "rtsp://")
TIMEOUT_MS = 3000


def _is_url(cam) -> bool:
    return str(cam.index_or_path).startswith(URL_PREFIXES)


def _is_device(cam) -> bool:
    return str(cam.index_or_path).startswith("/dev/")


def _open(url: str) -> cv2.VideoCapture:
    return cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS],
    )


def _reopen(cam) -> cv2.VideoCapture:
    """A new capture of the camera's source with its settings."""
    src = str(cam.index_or_path)
    if not _is_device(cam):
        return _open(src)
    if not Path(src).exists():  # a USB camera that re-enumerates: the node comes back
        return cv2.VideoCapture()
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    if cap.isOpened():
        fourcc = getattr(cam.config, "fourcc", None)
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if cam.capture_width and cam.capture_height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.capture_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.capture_height)
        if cam.fps:
            cap.set(cv2.CAP_PROP_FPS, cam.fps)
    return cap


_orig_configure = camera_opencv.OpenCVCamera._configure_capture_settings
_orig_read = camera_opencv.OpenCVCamera._read_from_hardware


def _configure(self) -> None:
    if not _is_url(self):
        return _orig_configure(self)
    # reopen with short timeouts (connect() opened it with the 30 s defaults)
    cap = _open(str(self.index_or_path))
    if cap.isOpened():
        self.videocapture.release()
        self.videocapture = cap
    w = int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    h = int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if self.width is None or self.height is None:
        self.width, self.height = w, h
    elif (self.capture_width, self.capture_height) != (w, h):
        raise RuntimeError(
            f"{self}: stream is {w}x{h}, config asks {self.capture_width}x{self.capture_height}"
        )
    if self.fps is None:
        self.fps = self.videocapture.get(cv2.CAP_PROP_FPS) or 30


def _read(self):
    if not (_is_url(self) or _is_device(self)):
        return _orig_read(self)
    if self.videocapture is None:
        raise DeviceNotConnectedError(f"{self} videocapture is not initialized")
    ok, frame = self.videocapture.read()
    if ok:
        return frame
    t0 = time.time()
    print(f"[stream] {self}: no frame, reopening until it comes back", flush=True)
    # LeRobot's is_connected is videocapture.isOpened(), and a camera that is
    # not connected makes the whole robot "not connected" (the client then
    # crashes). While reconnecting, is_connected reports True (_reconnecting).
    # A V4L2 device opens only once, so its old capture is released first; a
    # URL keeps the old capture until the new one delivers a frame.
    self._reconnecting = True
    try:
        if _is_device(self):
            self.videocapture.release()
        while True:
            stop = getattr(self, "stop_event", None)
            if stop is not None and stop.is_set():
                raise DeviceNotConnectedError(f"{self} stopped while reconnecting")
            time.sleep(0.5)
            new = _reopen(self)
            ok, frame = new.read() if new.isOpened() else (False, None)
            if not ok:
                new.release()
                continue
            old, self.videocapture = self.videocapture, new
            try:
                old.release()
            except Exception:
                pass
            print(f"[stream] {self}: frames again after {time.time() - t0:.1f} s", flush=True)
            return frame
    finally:
        self._reconnecting = False


_orig_is_connected = camera_opencv.OpenCVCamera.is_connected


def _is_connected(self) -> bool:
    if getattr(self, "_reconnecting", False):
        return True
    return _orig_is_connected.fget(self)


camera_opencv.OpenCVCamera._configure_capture_settings = _configure
camera_opencv.OpenCVCamera._read_from_hardware = _read
camera_opencv.OpenCVCamera.is_connected = property(_is_connected)

# -- the page: show the model of the server ----------------------------------
# The server names its checkpoint in the handshake of each session (meta "arm");
# it has no endpoint to ask before that, so the page fills the line at the first
# Start and keeps it.

PANEL_HTML = '<aside class="panel">'
BADGE_HTML = """
    <div class="model-badge" aria-label="Model">
      <div class="mb-top">
        <span class="mb-name">Praxis-1 &middot; SO-101</span>
        <span class="mb-tag">Zero-shot</span>
      </div>
      <div id="model" class="mb-detail">Checkpoint shown after Start</div>
    </div>"""
BADGE_CSS = """
  .model-badge { display: flex; flex-direction: column; gap: 6px; padding: 16px 20px;
    border-radius: var(--radius); color: #fff;
    background: linear-gradient(135deg, #4338ca 0%, #7c3aed 100%);
    box-shadow: 0 6px 20px rgba(76, 29, 149, 0.25); }
  .mb-top { display: flex; align-items: center; justify-content: space-between;
    gap: 12px; flex-wrap: wrap; }
  .mb-name { font-size: 24px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; }
  .mb-tag { flex: none; padding: 4px 12px; border-radius: 999px; background: #fff;
    color: #4338ca; font-size: 12px; font-weight: 800; letter-spacing: 0.08em;
    text-transform: uppercase; }
  .mb-detail { font-size: 13px; opacity: 0.88; font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere; }
</style>"""
MODEL_JS = (
    "$('model').textContent = s.model ? s.model"
    " + (s.model_settings ? ' \\u00b7 ' + s.model_settings : '')"
    " : 'Checkpoint shown after Start';\n    "
)
POLICY_JS = "$('policy').textContent ="


def _patch_client(mod) -> None:
    page = mod.PAGE
    if PANEL_HTML not in page or POLICY_JS not in page or "</style>" not in page:
        print("[run_so101] page layout changed upstream: no model badge", flush=True)
        return
    page = page.replace(PANEL_HTML, PANEL_HTML + BADGE_HTML, 1)
    page = page.replace("</style>", BADGE_CSS, 1)
    mod.PAGE = page.replace(POLICY_JS, MODEL_JS + POLICY_JS, 1)

    uis: list = []
    orig_init = mod.Ui.__init__

    def ui_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        uis.append(self)

    orig_open = mod.PolicyRun.open

    def run_open(self, *args, **kwargs):
        meta = orig_open(self, *args, **kwargs)
        settings = ", ".join(
            s
            for s in (
                meta.get("num_steps") is not None and f"{meta['num_steps']} steps",
                meta.get("cfg_video_scale") is not None and f"video CFG {meta['cfg_video_scale']}",
                meta.get("schedule"),
            )
            if s
        )
        for ui in uis:
            ui.update(model=meta.get("arm") or "unknown", model_settings=settings)
        return meta

    mod.Ui.__init__ = ui_init
    mod.PolicyRun.open = run_open


client = Path(os.environ.get("PRAXIS_DIR", Path.home() / "praxis-1-oss")) / "demo" / "so101" / "so101_client.py"
if not client.exists():  # a copy next to the praxis-1-oss checkout
    client = Path(__file__).resolve().parent / "demo" / "so101" / "so101_client.py"
sys.argv[0] = str(client)
spec = importlib.util.spec_from_file_location("so101_client", client)
mod = importlib.util.module_from_spec(spec)
sys.modules["so101_client"] = mod
spec.loader.exec_module(mod)
_patch_client(mod)
mod.main()
