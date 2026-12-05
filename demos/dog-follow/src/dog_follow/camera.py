"""The camera on its own USB cable: a Grove Vision AI V2 (or a XIAO ESP32-S3 Sense running
firmware/xiao-esp32s3/xiao_cam) that sends a JPEG of every frame.

Same cable and port as ``fly-pursuit --camera usb`` (whose SSCMA parser this reuses), but asks
for images (``AT+SAMPLE=-1``) instead of the face model's boxes, so the laptop can look for a
colour itself. Measured on a Bittle X (2026-12-01): about 11-12 images a second arrive at
921600 baud.
"""

from __future__ import annotations

import base64
import threading
import time

CMD_SAMPLE = b"AT+SAMPLE=-1\r"  # an image every frame, no model
CMD_INVOKE_IMG = b"AT+INVOKE=-1,0,0\r"  # model + image (fallback)
CMD_BREAK = b"AT+BREAK\r"


class FrameReader:
    """Feeds on bytes from the camera's port, keeps the newest JPEG."""

    def __init__(self):
        from fly_pursuit.usbcam import SSCMAParser

        self.parser = SSCMAParser(max_line=200_000)  # an image line is ~10-30 kB
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.t = 0.0
        self.frames = 0

    def feed(self, data: bytes, t: float) -> None:
        for obj in self.parser.feed(data):
            d = obj.get("data")
            img = d.get("image") if isinstance(d, dict) else None
            if isinstance(img, str) and img:
                try:
                    jpeg = base64.b64decode(img)
                except ValueError:
                    continue
                with self.lock:
                    self.jpeg, self.t = jpeg, t
                    self.frames += 1

    def latest(self) -> tuple[bytes | None, float]:
        with self.lock:
            return self.jpeg, self.t


def xiao_port() -> str | None:
    """A XIAO ESP32-S3 Sense running firmware/xiao-esp32s3/xiao_cam speaks the same lines as the
    Grove camera; it shows up as Espressif's own USB serial (VID 0x303A) instead of a CH343."""
    from serial.tools import list_ports

    return next((p.device for p in list_ports.comports() if p.vid == 0x303A), None)


class Camera:
    def __init__(self, port: str, reader: FrameReader, cmd: bytes):
        self.port, self.reader, self.cmd = port, reader, cmd
        self.ser = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def start(self) -> None:
        from fly_pursuit import usbcam

        self.ser = usbcam.open_serial(self.port, usbcam.BAUD)
        usbcam._read_for(self.ser, usbcam.BOOT_WAIT_S, b"INIT@STAT")  # opening restarts it
        self.ser.write(self.cmd)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data = self.ser.read(max(1, self.ser.in_waiting or 0))
            except Exception as e:  # noqa: BLE001
                self.error = f"camera cable: {e}"
                return
            if data:
                self.reader.feed(data, time.monotonic())

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(1.0)
        if self.ser is not None:
            for f in (lambda: self.ser.write(CMD_BREAK), self.ser.close):
                try:
                    f()
                except Exception:  # noqa: BLE001, S110
                    pass
