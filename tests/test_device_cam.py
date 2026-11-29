"""Check so101_stream_client's device-camera patch through a simulated drop.

The camera is opened through a symlink under /dev/shm (a /dev/ path, so the
patch treats it as a device). The drop: the capture is released under the
running reader thread (its reads fail, as on a USB disconnect) and the node is
hidden for 2 s, then restored. The camera must stay is_connected with a live
reader thread, and deliver fresh frames afterwards.
"""

import os
import sys
import tempfile
import time

src = open(sys.path[0] + "/../client/so101_stream_client.py").read().split("client = Path")[0]
exec(compile(src, "so101_stream_client.py", "exec"))
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera  # noqa: E402
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: E402

real = sys.argv[1]
d = tempfile.mkdtemp(dir="/dev/shm")
link = os.path.join(d, "cam")
os.symlink(real, link)
cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=link, width=640, height=480, fps=30, fourcc="MJPG"))
cam.connect()
cam.read_latest(max_age_ms=200)
print("connect + read OK")

os.unlink(link)
cam.videocapture.release()  # reads now fail, as on a disconnect
always = True
t = time.time()
while time.time() - t < 2:
    always &= cam.is_connected and cam.thread.is_alive()
    time.sleep(0.05)
os.symlink(real, link)
got = None
t = time.time()
while time.time() - t < 10:
    always &= cam.is_connected and cam.thread.is_alive()
    try:
        cam.read_latest(max_age_ms=200)
        got = time.time() - t
        break
    except Exception:
        time.sleep(0.05)
print("connected throughout:", always, "| fresh frame after node back:", None if got is None else f"{got:.1f} s")
cam.disconnect()
os.unlink(link)
os.rmdir(d)
print("PASS" if always and got is not None else "FAIL")
