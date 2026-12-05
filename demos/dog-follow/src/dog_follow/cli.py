"""dog-follow: a Bittle follows a green target and turns away from orange.

The camera (Grove Vision AI V2) is plugged into the laptop by its own USB-C cable; the follower
is driven over Bluetooth or USB. Orange is the target hue and green is an avoidance cue by default.

    uv run dog-follow --mock --open                     # simulator: a drawn target drives around
    uv run dog-follow --mock --benchmark 60             # every brain on the simulator, scores
    uv run dog-follow --watch --open                    # real camera, no robot: check the colour
    uv run flybrain-bittle ble-run -- uv run dog-follow --ble Bittle05 --i-have-space --open

Each loop (10 a second): find the biggest green and orange patches -> target direction and width ->
smooth them (walking sways the camera) -> the fly's pursuit circuit turns the direction into a
turn command -> the turn command and the width pick a gait (stand, crawl, walk, curve, turn in
place). When the target leaves the picture the follower turns toward where it was last seen
for a few seconds, then stands.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import threading
import time
import webbrowser
from pathlib import Path

from flybrain_demo_api import status

from .steer import BRAINS, Legs, Smoother, choose_gait, make_brain, search_gait
from .vision import find_colors, hex_rgb

NAME = "dog-follow"


def color_arg(value: str) -> str:
    try:
        hex_rgb(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return value.lower()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=NAME, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    link = p.add_mutually_exclusive_group()  # the Flydeck contract: --mock, --port, --ble
    link.add_argument(
        "--mock",
        action="store_true",
        help="simulator: drawn target and camera (with --camera-port: the real camera, simulated robot)",
    )
    link.add_argument("--port", metavar="PATH", help="the follower's USB serial port")
    link.add_argument(
        "--ble",
        nargs="?",
        const="",
        default=None,
        metavar="NAME",
        help="the follower over Bluetooth; optional name, e.g. Bittle05",
    )
    link.add_argument("--watch", action="store_true", help="real camera only, no robot")
    p.add_argument("--http-port", type=int, default=8770, help="live view port (0 = any)")
    p.add_argument("--open", action="store_true", help="open the live view in a browser")
    p.add_argument("--no-open", action="store_true", help="never open a browser")
    p.add_argument("--i-have-space", action="store_true", help="let the real robot walk")
    p.add_argument(
        "--pickup",
        action="store_true",
        help="once a centered green target reaches the stop-height threshold, open the claw, "
        "step forward, then close it (Bittle X+Arm only)",
    )
    p.add_argument(
        "--pickup-step-s",
        type=float,
        default=0.4,
        help="seconds to step forward during the one-time pickup move",
    )
    p.add_argument(
        "--pickup-center-deg",
        type=float,
        default=10.0,
        help="target must be within this many degrees of centre before pickup",
    )
    p.add_argument("--duration", type=float, default=0, help="stop after S seconds (0: never)")
    p.add_argument(
        "--stop-height", type=float, default=0.70,
        help="stop when the largest target-color patch is taller than this fraction of the image",
    )
    p.add_argument(
        "--brain",
        choices=BRAINS,
        default="connectome",
        help="what turns the direction into a turn command",
    )
    p.add_argument(
        "--benchmark",
        type=float,
        metavar="S",
        default=0,
        help="with --mock: run every brain for S simulated seconds, print scores",
    )
    p.add_argument("--seeds", type=int, default=3, help="--benchmark: target paths per brain")
    p.add_argument("--seed", type=int, default=0, help="simulator: which target path")

    cam = p.add_argument_group("camera")
    cam.add_argument(
        "--camera-port",
        default="",
        help="the camera's serial port, or socket://flybrain-cam.local:3333 for the XIAO over Wi-Fi "
        "(default: probe USB)",
    )
    cam.add_argument("--camera-cmd", choices=["sample", "invoke"], default="sample")
    cam.add_argument("--camera-fov", type=float, default=60.0)
    cam.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=90,
        help="turn the image clockwise by this much first (the camera sits "
        "turned in the mouth: 90 on the robot this was built on)",
    )
    cam.add_argument(
        "--warmup-s",
        type=float,
        default=2.5,
        help="ignore the first frames while the camera sets its exposure",
    )

    col = p.add_argument_group("color detection")
    col.add_argument("--target-color", type=color_arg, default="#b6bf00", help="hex color to follow")
    col.add_argument(
        "--avoid-color", type=color_arg, default="#cf8659", help="hex color that triggers avoidance"
    )
    col.add_argument(
        "--color-hue-tolerance", type=float, default=14.0,
        help="hue tolerance around each color, in degrees",
    )
    col.add_argument("--color-sat-min", type=int, default=55)
    col.add_argument("--color-val-min", type=int, default=45)
    # Kept for compatibility with older scripts that use the yellow-only helper.
    col.add_argument("--hue-min", type=int, default=15, help=argparse.SUPPRESS)
    col.add_argument("--hue-max", type=int, default=50, help=argparse.SUPPRESS)
    col.add_argument("--sat-min", type=int, default=55, help=argparse.SUPPRESS)
    col.add_argument("--val-min", type=int, default=90, help=argparse.SUPPRESS)
    col.add_argument("--min-pixels", type=int, default=150, help="smaller patches are ignored")
    col.add_argument(
        "--join-px", type=int, default=6, help="yellow patches closer than this count as one target"
    )

    st = p.add_argument_group("steering")
    st.add_argument(
        "--smooth-s",
        type=float,
        default=0.6,
        help="average the direction over about this long (walking sways the camera)",
    )
    st.add_argument(
        "--stop-width",
        type=float,
        default=0.85,
        help="stand when the target is this wide (share of the picture)",
    )
    st.add_argument("--go-width", type=float, default=0.60, help="walk again below this")
    st.add_argument("--slow-width", type=float, default=0.55, help="crawl from this width")
    st.add_argument(
        "--spin-turn",
        type=float,
        default=95.0,
        help="deg/s: turn in place above this (about 19 deg off centre)",
    )
    st.add_argument(
        "--curve-turn",
        type=float,
        default=40.0,
        help="deg/s: walk in a curve above this (about 8 deg off centre)",
    )
    st.add_argument(
        "--min-gait-s",
        type=float,
        default=1.2,
        help="let a gait run at least this long (about one step cycle)",
    )
    st.add_argument("--lost-s", type=float, default=0.5, help="target lost after this long")
    st.add_argument(
        "--search-s",
        type=float,
        default=4.0,
        help="then turn toward where it was last seen for this long (0: never)",
    )
    st.add_argument(
        "--turn-sign",
        type=int,
        choices=[1, -1],
        default=1,
        help="-1 if vtL / wkL turn the robot right",
    )

    dbg = p.add_argument_group("debugging")
    dbg.add_argument("--debug-dir", type=Path, help="save an annotated frame twice a second")
    dbg.add_argument("--save-raw", action="store_true", help="with --debug-dir: also the JPEGs")
    return p


def fail(code: int, message: str) -> int:
    print(f"{NAME}: {message}", file=sys.stderr)
    status.failed(message)
    return code


def pickup_once(bot, legs: Legs, stop: threading.Event, step_s: float) -> bool:
    """Open the arm claw, take one short forward step, stop, and close the claw."""
    from flybrain_edge.bittle.protocol import JOINT_CLAW

    claw_open, claw_closed = 60, -5  # Bittle X+Arm calibration used by arm-fetch
    print("pickup: opening claw", flush=True)
    bot.set_joint(JOINT_CLAW, claw_open)
    if stop.wait(1.0):  # let the claw reach its open position before walking
        return False

    print(f"pickup: stepping forward for {step_s:.2f}s", flush=True)
    legs.want("wkF", time.monotonic(), force=True)
    interrupted = stop.wait(step_s)
    legs.want("up", time.monotonic(), force=True)
    stopped = bot.flush_commands(timeout=8.0)  # wait for the stop skill before closing
    if interrupted or not stopped:
        if not stopped:
            print("pickup: stop was not acknowledged; leaving the claw open", flush=True)
        return False

    bot.set_joint(JOINT_CLAW, claw_closed)
    print("pickup: claw closed", flush=True)
    return True


class Follower:
    """One decision per call: frame in, gait out. Shared by the live loop and the benchmark."""

    def __init__(self, a, legs: Legs):
        self.a, self.legs = a, legs
        self.brain = make_brain(a.brain)
        self.smooth = Smoother(a.smooth_s)
        self.last_seen = -1e9
        self.avoid_sight = None
        self.last_avoid = -1e9
        self.sight = None  # smoothed
        self.raw_sight = None  # latest unsmoothed target size for the stop threshold
        self.turn: float | None = None
        self.searching = False

    def step(self, raw, avoid_raw, now: float, dt: float) -> str:
        """Update from fresh green target and orange avoid sightings, if any."""
        a = self.a
        if raw is not None:
            if now - self.last_seen > a.lost_s:
                self.smooth.reset()
                self.brain.reset()
            self.sight = self.smooth.add(raw, dt)
            self.raw_sight = raw
            self.last_seen = now
        if avoid_raw is not None:
            self.avoid_sight = avoid_raw
            self.last_avoid = now
        seen = self.sight is not None and now - self.last_seen < a.lost_s
        self.turn = None
        if seen:
            self.turn = math.degrees(self.brain.step(math.radians(self.sight.bearing_deg), dt).turn)
        gait = choose_gait(self.turn, self.sight.width_frac if seen else None, self.legs.current, a)
        avoiding = self.avoid_sight is not None and now - self.last_avoid < a.lost_s
        self.searching = (
            not seen
            and self.sight is not None
            and a.search_s > 0
            and now - self.last_seen < a.lost_s + a.search_s
            and self.sight.width_frac < a.stop_width  # not lost because it was right there
        )
        if self.searching:
            gait = search_gait(self.sight.bearing_deg)
        stopping = seen and self.raw_sight.height_frac > a.stop_height
        if stopping:
            self.turn = 0.0
            gait = "up"
        elif avoiding:
            # Turn away from orange; if centered, go toward the visible green target side.
            side = self.avoid_sight.bearing_deg
            if abs(side) < 4.0:
                self.turn = (
                    math.copysign(120.0, self.sight.bearing_deg)
                    if seen and abs(self.sight.bearing_deg) >= 4.0
                    else 120.0
                )
            else:
                self.turn = -math.copysign(120.0, side)
            gait = "vtL" if self.turn > 0 else "vtR"
        self.legs.want(gait, now, force=avoiding)
        self.seen = seen
        self.avoiding = avoiding
        self.stopping = stopping
        return gait

    def describe(self, gait: str, sent: bool) -> list[str]:
        tail = "" if sent else "  (not sent)"
        if self.stopping:
            return [
                f"green target height {self.raw_sight.height_frac:.0%} > {self.a.stop_height:.0%} screen",
                f"stopping in front of green  ->  {gait}{tail}",
            ]
        if self.avoiding:
            return [
                f"orange avoid color at {self.avoid_sight.bearing_deg:+.1f} deg",
                f"turning away {self.turn:+.0f} deg/s  ->  {gait}{tail}",
            ]
        if self.seen:
            s = self.sight
            return [
                (
                    f"target {s.bearing_deg:+5.1f} deg (+ = left)   width {s.width_frac:.2f} "
                    f"(stop >= {self.a.stop_width:.2f}, walk < {self.a.go_width:.2f})"
                ),
                f"{self.a.brain} turn {self.turn:+6.1f} deg/s  ->  {gait}{tail}",
            ]
        if self.searching:
            lost = time.monotonic() - self.last_seen
            return [f"lost it: searching ({lost:.1f} s)  ->  {gait}{tail}"]
        return [f"no target  ->  up{tail}"]


def benchmark(a) -> int:
    """Every brain on the simulator, in simulated time (no threads, as fast as it runs)."""
    from .sim import SimWorld

    print(
        f"{'brain':14s} {'in view':>8s} {'|bearing|':>10s} {'distance':>9s} "
        f"{'near':>6s} {'touches':>8s} {'commands/min':>13s}"
    )
    dt = 0.1
    for brain in BRAINS:
        rows = []
        for seed in range(a.seeds):
            a.brain = brain
            legs = Legs(None, a.min_gait_s, a.turn_sign)
            f = Follower(a, legs)
            w = SimWorld(seed=seed)
            n = int(a.benchmark / dt)
            for i in range(n):
                t = i * dt
                w.step(dt, legs.current)
                sight, avoid = (
                    find_colors(
                        w.render(
                            legs.current,
                            a.rotate,
                            target_color=hex_rgb(a.target_color),
                            avoid_color=hex_rgb(a.avoid_color),
                        ),
                        a,
                    )
                    if t >= 0.5
                    else (None, None)
                )
                f.step(sight, avoid, t, dt)
            rows.append((w.stats.summary(), legs.sent / (a.benchmark / 60)))
        m = {k: sum(r[0][k] for r in rows) / len(rows) for k in rows[0][0]}
        cpm = sum(r[1] for r in rows) / len(rows)
        print(
            f"{brain:14s} {m['in_view']:8.0%} {m['mean_abs_bearing_deg']:9.1f}° "
            f"{m['mean_distance_cm']:7.1f}cm {m['near_share']:6.0%} {m['touches']:8.1f} "
            f"{cpm:13.0f}"
        )
    print(
        f"({a.seeds} target paths x {a.benchmark:.0f} simulated s each; 'near' = target in "
        "view and 8-40 cm away; the simulator's gait speeds and sway are assumed)"
    )
    return 0


def main(argv: list[str] | None = None, camera=None, bot=None) -> int:
    a = build_parser().parse_args(argv)
    if a.benchmark:
        if not a.mock:
            return fail(2, "--benchmark runs on the simulator: add --mock")
        return benchmark(a)

    # Safety rule 1: the first Ctrl-C / Stop / SIGTERM only asks the loop to finish.
    stop = threading.Event()

    def on_signal(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

    real_robot = a.port is not None or a.ble is not None
    walking = a.mock or (real_robot and a.i_have_space)
    if a.pickup and not a.mock and (not real_robot or not a.i_have_space or a.watch):
        return fail(2, "--pickup requires a walking robot; add --port/--ble and --i-have-space")
    if a.pickup and (a.pickup_step_s <= 0 or a.pickup_center_deg < 0):
        return fail(2, "--pickup-step-s must be positive and --pickup-center-deg non-negative")
    if real_robot and not a.i_have_space:
        print(f"{NAME}: observe only: add --i-have-space to let the robot walk", flush=True)

    sent_gait = ["up"]
    legs_holder: list[Legs] = []

    # ---- the camera
    if camera is None:
        if a.mock and not a.camera_port:  # --mock --camera-port: real camera, simulated robot
            from .sim import SimCamera, SimWorld

            camera = SimCamera(
                SimWorld(seed=a.seed),
                lambda: sent_gait[0],
                rotate=a.rotate,
                target_color=hex_rgb(a.target_color),
                avoid_color=hex_rgb(a.avoid_color),
            )
        else:
            from fly_pursuit import usbcam

            from .camera import CMD_INVOKE_IMG, CMD_SAMPLE, Camera, FrameReader, xiao_port

            if a.camera_port and "://" not in a.camera_port and not Path(a.camera_port).exists():
                import glob

                found = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*"))
                return fail(
                    4,
                    f"no such camera port {a.camera_port}; USB serial ports now: "
                    f"{', '.join(found) or 'none (is the camera plugged in?)'}",
                )
            port = a.camera_port or usbcam.find_camera_port(skip=[a.port]) or xiao_port()
            if not port:
                return fail(
                    4,
                    "camera not found: plug its USB-C cable into the laptop, or give --camera-port",
                )
            cmd = CMD_SAMPLE if a.camera_cmd == "sample" else CMD_INVOKE_IMG
            camera = Camera(port, FrameReader(), cmd)
    reader = camera.reader

    # ---- the robot
    if bot is None and not a.watch:
        from flybrain_edge.bittle import Bittle, MockBittle, MockTransport, open_transport

        bot = Bittle(
            MockTransport(MockBittle()) if a.mock else open_transport(port=a.port, ble=a.ble)
        )
    status.state("connecting")
    if bot is not None:
        from flybrain_edge.bittle import TransportError
        from flybrain_edge.bittle.robot import BittleError

        print("connecting to the robot ...", flush=True)
        try:
            bot.connect(boot_timeout=0.5 if a.mock else 12.0)
        except (TransportError, BittleError, OSError) as e:
            return fail(4, f"cannot connect to the robot: {e}")
        if not a.mock and not bot.model:
            bot.close()
            return fail(
                4,
                "robot did not identify itself as OpenCat; no gait commands sent. "
                "Check the robot COM port, battery power, and whether another app has the port open",
            )
        if a.pickup and not a.mock and "Arm" not in (bot.model or ""):
            bot.close()
            return fail(2, f"--pickup requires Bittle X+Arm firmware; robot reports {bot.model!r}")
        print("connected; standing up (kup) ...", flush=True)
        stood = bot.skill("up", timeout=5.0)
        print("stood up" if stood else "WARNING: no answer to kup (stand)", flush=True)
        bot.set_joint(0, 0)  # head straight: the camera looks where the body points

    def on_send(skill: str) -> None:
        sent_gait[0] = skill

    legs = Legs(bot if walking else None, a.min_gait_s, a.turn_sign, on_send=on_send)
    legs_holder.append(legs)
    follower = Follower(a, legs)
    pickup_attempted = False

    # ---- the live view (also Flydeck's dashboard)
    from .view import Preview

    try:
        preview = Preview(a.http_port)
    except OSError as e:
        if bot is not None:
            bot.close()
        return fail(5, f"live view port {a.http_port} unavailable ({e})")
    print(f"live camera view: {preview.url}", flush=True)
    if a.open and not a.no_open:
        webbrowser.open(preview.url)
    if a.debug_dir:
        a.debug_dir.mkdir(parents=True, exist_ok=True)

    code = 0
    try:
        try:
            camera.start()
        except OSError as e:
            return (code := fail(4, f"camera port {camera.port}: {e}"))
        status.ready(preview.url)
        status.state("running", "following" if walking else "observing")
        print(f"camera on {camera.port}; brain: {a.brain}; walking: {walking}", flush=True)
        t0 = last = time.monotonic()
        next_debug = 0.0
        last_frame_t = 0.0
        while not stop.wait(max(0.0, 0.1 - (time.monotonic() - last))):
            now = time.monotonic()
            dt, last = now - last, now
            if a.duration and now - t0 > a.duration:
                break
            if camera.error:
                code = fail(1, camera.error)
                break
            jpeg, t_frame = reader.latest()
            sight, avoid, view, fresh = None, None, {}, False
            if jpeg is not None and t_frame != last_frame_t and now - t0 >= a.warmup_s:
                last_frame_t, fresh = t_frame, True
                dbg = None
                if a.debug_dir and now >= next_debug:
                    dbg, next_debug = a.debug_dir / f"{now - t0:07.2f}.png", now + 0.5
                    if a.save_raw:
                        (a.debug_dir / f"{now - t0:07.2f}_raw.jpg").write_bytes(jpeg)
                sight, avoid = find_colors(jpeg, a, dbg, view)
            gait = follower.step(sight, avoid, now, dt)
            centered = (
                follower.sight is not None
                and abs(follower.sight.bearing_deg) <= a.pickup_center_deg
            )
            if (
                a.pickup
                and not pickup_attempted
                and bot is not None
                and follower.stopping
                and not follower.avoiding
                and centered
            ):
                pickup_attempted = True
                pickup_once(bot, legs, stop, a.pickup_step_s)
            lines = follower.describe(gait, walking)
            print(f"{now - t0:6.1f}s  " + "   ".join(lines), flush=True)
            if fresh and "overlay" in view:
                preview.push(
                    view["overlay"],
                    view.get("box") if sight else None,
                    lines,
                    view.get("avoid_box") if avoid else None,
                )
            if reader.frames == 0 and now - t0 > 8:
                status.state("attention", "no images from the camera: check its cable")
    finally:
        preview.close()
        camera.stop()
        if bot is not None:
            bot.close()  # always rests the robot
        print(f"frames received: {reader.frames}; gait commands sent: {legs.sent}", flush=True)
        if a.mock and hasattr(camera, "world"):
            print(f"simulator: {camera.world.stats.summary()}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
