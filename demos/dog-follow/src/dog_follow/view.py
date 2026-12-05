"""The live view: a tiny local web server with the annotated camera frames (MJPEG).

It doubles as the demo's dashboard for Flydeck (``status.ready(url)``).
"""

from __future__ import annotations

import io
import threading

PAGE = b"""<!doctype html><meta charset=utf-8><title>dog-follow camera</title>
<body style="margin:0;background:#111;color:#ddd;font:14px system-ui;text-align:center">
<p>What the follower sees. <b style="color:#b6bf00">Green</b>: pursuit target.
<b style="color:#cf8659">Orange</b>: avoid-color pixels.</p>
<img src="/stream" style="width:min(96vw,720px);image-rendering:pixelated">
</body>"""


class Preview:
    """A tiny local web server: http://127.0.0.1:<port>/ shows the annotated camera frames."""

    def __init__(self, port: int, actions: dict | None = None):
        """``actions``: name -> callable; a POST to /<name> calls it (buttons on the page)."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.jpeg: bytes | None = None
        self.seq = 0
        self.cond = threading.Condition()
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the terminal for the robot lines
                pass

            def do_POST(self):
                fn = (actions or {}).get(self.path.strip("/"))
                if fn is None:
                    self.send_error(404)
                    return
                fn()
                self.send_response(204)
                self.end_headers()

            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(PAGE)
                    return
                if self.path != "/stream":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                seen = -1
                try:
                    while True:
                        with preview.cond:
                            preview.cond.wait_for(lambda s=seen: preview.seq != s, timeout=2.0)
                            jpeg, seen = preview.jpeg, preview.seq
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def push(self, overlay, box, lines: list[str], avoid_box=None) -> None:
        from PIL import Image, ImageDraw

        k = 3
        big = overlay.resize((overlay.width * k, overlay.height * k), Image.NEAREST)
        d = ImageDraw.Draw(big)
        d.line([(big.width // 2, 0), (big.width // 2, big.height)], fill=(255, 255, 255), width=1)
        if box is not None:
            x0, y0, x1, y1 = box
            d.rectangle(
                [x0 * k, y0 * k, (x1 + 1) * k, (y1 + 1) * k], outline=(182, 191, 0), width=3
            )
        if avoid_box is not None:
            x0, y0, x1, y1 = avoid_box
            d.rectangle(
                [x0 * k, y0 * k, (x1 + 1) * k, (y1 + 1) * k], outline=(207, 134, 89), width=3
            )
        d.rectangle([0, 0, big.width, 18 * len(lines) + 8], fill=(0, 0, 0))
        for i, line in enumerate(lines):
            d.text((8, 5 + 18 * i), line, fill=(255, 255, 255))
        buf = io.BytesIO()
        big.save(buf, "JPEG", quality=80)
        with self.cond:
            self.jpeg, self.seq = buf.getvalue(), self.seq + 1
            self.cond.notify_all()

    def close(self) -> None:
        self.server.shutdown()
