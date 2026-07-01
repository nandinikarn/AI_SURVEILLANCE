"""
stream_server.py
-----------------
Serves the latest annotated frame as a live MJPEG video stream over HTTP,
with simple username/password protection so the feed isn't wide open to
anyone who finds the URL.

This runs in a background thread alongside the main detection loop in
main.py. The detection loop calls update_frame() every iteration;
this server just serves whatever the latest frame is, to any browser that
connects.

Requires: pip install flask
"""

import threading
import time
import logging

import cv2
from flask import Flask, Response, request

import config

log = logging.getLogger("stream_server")

app = Flask(__name__)

_latest_frame = None
_frame_lock = threading.Lock()


def update_frame(frame):
    """Called by the main detection loop every iteration with the latest
    annotated frame (boxes + labels already drawn on it)."""
    global _latest_frame
    with _frame_lock:
        _latest_frame = frame.copy()


def _check_auth(username: str, password: str) -> bool:
    return username == config.STREAM_USERNAME and password == config.STREAM_PASSWORD


def _authenticate():
    return Response(
        "Login required to view this stream.",
        401,
        {"WWW-Authenticate": 'Basic realm="Surveillance Feed"'},
    )


@app.before_request
def _require_auth():
    auth = request.authorization
    if not config.STREAM_PASSWORD:
        return  # no password configured -- allow through (not recommended)
    if not auth or not _check_auth(auth.username, auth.password):
        return _authenticate()


def _mjpeg_generator():
    """Yields frames forever in the multipart/x-mixed-replace format that
    browsers know how to render as live video."""
    while True:
        with _frame_lock:
            frame = _latest_frame.copy() if _latest_frame is not None else None

        if frame is None:
            time.sleep(0.05)
            continue

        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        )
        time.sleep(1 / config.STREAM_FPS)


@app.route("/")
def index():
    return """
    <html>
      <head><title>Live surveillance feed</title></head>
      <body style="margin:0;background:#111;display:flex;justify-content:center;">
        <img src="/video_feed" style="max-width:100%;height:auto;">
      </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def start_server_in_background():
    """Starts the Flask server on a background thread so it doesn't block
    the main detection loop. Call this once before run()."""
    def _run():
        log.info("Starting stream server on http://0.0.0.0:%s", config.STREAM_PORT)
        app.run(host="0.0.0.0", port=config.STREAM_PORT, debug=False, use_reloader=False)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread