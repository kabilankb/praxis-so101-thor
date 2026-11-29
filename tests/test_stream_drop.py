"""Check so101_stream_client's URL-camera patch through a stream outage.

A local MJPEG server sends frames, stops for 6 s, then comes back. The camera
must stay is_connected the whole time and deliver fresh frames afterwards.
"""

import http.server
import socketserver
import sys
import threading
import time

import cv2
import numpy as np

sys.argv = ["x"]
import runpy  # noqa: E402

# load the patches without running the client
src = open(sys.path[0] + "/../client/so101_stream_client.py").read().split("client = Path")[0]
exec(compile(src, "so101_stream_client.py", "exec"))
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera  # noqa: E402
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: E402

PORT = 8799
JPG = cv2.imencode(".jpg", np.full((480, 640, 3), 128, np.uint8))[1].tobytes()


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.end_headers()
        try:
            while not getattr(self.server, "dead", False):
                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(JPG))
                self.wfile.write(JPG + b"\r\n")
                time.sleep(1 / 30)
        except Exception:
            pass


def serve():
    s = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), H)
    s.allow_reuse_address = True
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


socketserver.ThreadingTCPServer.allow_reuse_address = True
srv = serve()
cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=f"http://127.0.0.1:{PORT}/x.mjpg", width=640, height=480, fps=30))
cam.connect()
print("connected", cam.is_connected)
time.sleep(1)
srv.dead = True
srv.shutdown()
srv.server_close()
print("server down")
always = True
t = time.time()
while time.time() - t < 6:
    always &= cam.is_connected and cam.thread.is_alive()
    time.sleep(0.1)
srv = serve()
print("server up")
t = time.time()
got = None
while time.time() - t < 10:
    try:
        cam.read_latest(max_age_ms=200)
        got = time.time() - t
        break
    except Exception:
        time.sleep(0.1)
print("connected throughout outage:", always, "| fresh frame after restart:", None if got is None else f"{got:.1f} s")
cam.disconnect()
print("PASS" if always and got is not None else "FAIL")
