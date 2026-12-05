"""The simulator (``--mock``): a drawn target, avoid patch, and camera.

A follower and green target share a flat floor. An orange patch in the target's path exercises
avoidance. The camera draws the scene in the same 240 x 240 JPEG format as the real one, so the
whole pipeline (color detection, smoothing, circuit, gaits) runs unchanged.
The follower moves by the gait it was last sent.

ASSUMED, not measured: the gait speeds below, the camera height and field of view (60 deg,
as fly-pursuit assumes), and the body sway while walking (+-7 deg at 1.7 Hz, chosen to match
the 0.6 s left-right flips seen in a robot run's log). Scores from here say how the steering
copes with these assumptions, not how the robot will do.
"""

from __future__ import annotations

import base64
import io
import json
import math
import random
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .camera import FrameReader
from .vision import hex_rgb

FRAME = 240
FOV_DEG = 60.0
FOCAL = FRAME / 2 / math.tan(math.radians(FOV_DEG / 2))  # pixels
TARGET_W_CM = 10.0
TARGET_H_CM = 8.0
CAM_HEIGHT_CM = 5.0
HORIZON = 110

# gait -> (forward cm/s, turn deg/s, + = left). ASSUMED.
GAITS = {
    "up": (0.0, 0.0),
    "wkF": (12.0, 0.0),
    "crF": (5.0, 0.0),
    "wkL": (10.0, 25.0),
    "wkR": (10.0, -25.0),
    "vtL": (0.0, 45.0),
    "vtR": (0.0, -45.0),
}
SWAY_DEG, SWAY_HZ = 7.0, 1.7
BUMP_CM = 4.0  # the follower cannot get closer than this to the target (a touch)


@dataclass
class Stats:
    t: float = 0.0
    in_view: float = 0.0
    abs_bearing: float = 0.0  # integral of |true bearing| while in view
    dist: float = 0.0  # integral of distance
    near: float = 0.0  # time between 8 and 40 cm behind the target
    bumps: int = 0
    _touching: bool = False

    def summary(self) -> dict:
        t = max(self.t, 1e-9)
        return {
            "seconds": round(self.t, 1),
            "in_view": round(self.in_view / t, 3),
            "mean_abs_bearing_deg": round(self.abs_bearing / max(self.in_view, 1e-9), 1),
            "mean_distance_cm": round(self.dist / t, 1),
            "near_share": round(self.near / t, 3),
            "touches": self.bumps,
        }


@dataclass
class SimWorld:
    seed: int = 0
    target_speed: float = 6.0  # cm/s
    fx: float = 0.0
    fy: float = 0.0
    fh: float = 0.0  # follower heading, deg (0 = +x)
    tx: float = 30.0
    ty: float = 0.0
    th: float = 0.0
    t: float = 0.0
    stats: Stats = field(default_factory=Stats)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.phase = self.rng.uniform(0, 2 * math.pi)

    def target_turn_rate(self) -> float:
        return 22.0 * math.sin(2 * math.pi * self.t / 16.0 + self.phase)

    def target_moving(self) -> bool:
        return (self.t % 20.0) < 16.0  # drives 16 s, waits 4 s

    def step(self, dt: float, gait: str) -> None:
        self.t += dt
        if self.target_moving():
            self.th += self.target_turn_rate() * dt
            self.tx += self.target_speed * dt * math.cos(math.radians(self.th))
            self.ty += self.target_speed * dt * math.sin(math.radians(self.th))
        v, w = GAITS.get(gait, (0.0, 0.0))
        self.fh += w * dt
        nx = self.fx + v * dt * math.cos(math.radians(self.fh))
        ny = self.fy + v * dt * math.sin(math.radians(self.fh))
        touching = math.hypot(self.tx - nx, self.ty - ny) < BUMP_CM + TARGET_W_CM / 2
        if not touching:
            self.fx, self.fy = nx, ny
        elif v > 0 and not self.stats._touching:
            self.stats.bumps += 1
        self.stats._touching = touching and v > 0
        self._score(dt)

    def relative(self) -> tuple[float, float]:
        """(distance cm, bearing deg, + = left) of the target from the follower's camera."""
        dx, dy = self.tx - self.fx, self.ty - self.fy
        b = math.degrees(math.atan2(dy, dx)) - self.fh
        b = (b + 180.0) % 360.0 - 180.0
        return math.hypot(dx, dy), b

    def _score(self, dt: float) -> None:
        d, b = self.relative()
        s = self.stats
        s.t += dt
        s.dist += d * dt
        if abs(b) < FOV_DEG / 2:
            s.in_view += dt
            s.abs_bearing += abs(b) * dt
        if 8.0 <= d <= 40.0 and abs(b) < FOV_DEG / 2:
            s.near += dt

    def render(
        self,
        gait: str,
        rotate: int = 0,
        target_color=(235, 205, 35),
        avoid_color=(182, 191, 0),
    ) -> bytes:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (FRAME, FRAME), (150, 150, 155))
        d = ImageDraw.Draw(img)
        d.rectangle([0, HORIZON, FRAME, FRAME], fill=(115, 110, 100))  # floor

        def draw_object(x: float, y: float, color, width_cm: float, height_cm: float):
            dx, dy = x - self.fx, y - self.fy
            obj_bearing = math.degrees(math.atan2(dy, dx)) - self.fh
            obj_bearing = (obj_bearing + 180.0) % 360.0 - 180.0
            if gait not in ("up",):
                obj_bearing += SWAY_DEG * math.sin(2 * math.pi * SWAY_HZ * self.t)
            z = math.hypot(dx, dy) * math.cos(math.radians(obj_bearing))
            if z > 1.0 and abs(obj_bearing) < 80:
                xc = FRAME / 2 - FOCAL * math.tan(math.radians(obj_bearing))
                w = FOCAL * width_cm / z
                h = FOCAL * height_cm / z
                bottom = HORIZON + FOCAL * CAM_HEIGHT_CM / z
                d.rectangle([xc - w / 2, bottom - h, xc + w / 2, bottom], fill=color)

        draw_object(self.tx, self.ty, target_color, TARGET_W_CM, TARGET_H_CM)
        # Offset the orange marker so it is visible beside, rather than occluding, the target.
        draw_object(12.0, 4.5, avoid_color, 8.0, 8.0)
        arr = np.asarray(img, dtype=np.int16)
        arr = arr + np.random.default_rng(int(self.t * 1000)).integers(-6, 7, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        if rotate:
            img = img.rotate(rotate, expand=True)  # the real camera sits turned in the mouth
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        return buf.getvalue()


class SimCamera:
    """Same interface as ``camera.Camera``: ``start``, ``stop``, ``reader``, ``port``, ``error``.
    Each frame it moves the world by the gait ``gait()`` returns, then draws it."""

    port = "simulator"

    def __init__(
        self,
        world: SimWorld,
        gait,
        rotate: int = 0,
        fps: float = 10.0,
        target_color=(182, 191, 0),
        avoid_color=(207, 134, 89),
    ):
        self.world, self.gait, self.rotate, self.fps = world, gait, rotate, fps
        self.target_color, self.avoid_color = target_color, avoid_color
        self.reader = FrameReader()
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def frame_line(self, gait: str) -> bytes:
        jpeg = self.world.render(gait, self.rotate, self.target_color, self.avoid_color)
        obj = {
            "type": 1,
            "name": "SAMPLE",
            "code": 0,
            "data": {"image": base64.b64encode(jpeg).decode()},
        }
        return (json.dumps(obj) + "\n").encode()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="sim-camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / self.fps
        last = time.monotonic()
        while not self._stop.wait(max(0.0, period - (time.monotonic() - last))):
            now = time.monotonic()
            dt, last = now - last, now
            g = self.gait()
            self.world.step(dt, g)
            self.reader.feed(self.frame_line(g), now)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)
