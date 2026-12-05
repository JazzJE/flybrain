"""Fetch a colored object with the arm: live view at http://127.0.0.1:8771/ with what the dog sees and
what it is trying to do. Aim at the colored blob (--brain: the fly's pursuit circuit with real,
shuffled or random wiring, a proportional baseline, or the first hand rule), walk in short bursts until it sits between
the claw tips (bottom of the image), then open claw, lower, close, lift.

uv run python scripts/arm-fetch/fetch.py [--dog PORT] [--cam PORT]   # Ctrl-C stops and rests it
uv run python scripts/arm-fetch/fetch.py --brain connectome          # the fly circuit aims the head
uv run python scripts/arm-fetch/fetch.py --sim                       # aiming only, no robot: all brains
Every run appends one line to scripts/arm-fetch/runs.jsonl (brain, moves, aim errors, how it ended).

Tried on a Bittle X+Arm (B10_250622) on a table, 2026-12-05, with a XIAO ESP32-S3 Sense camera
riding on the arm, mounted upside down. Body turns alone overshot; head aiming is untested.
"""

import argparse
import json
import math
import random
import signal
import threading
import time
import webbrowser

from dog_follow import view
from dog_follow.camera import CMD_SAMPLE, Camera, FrameReader
from dog_follow.cli import build_parser
from dog_follow.vision import find_colors
from flybrain_edge.bittle import Bittle, open_transport
from PIL import ImageDraw

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--dog", default="/dev/cu.usbmodem5AA90268271", help="the Bittle's USB serial port")
ap.add_argument("--cam", default="/dev/cu.usbmodem101", help="the XIAO camera's USB serial port")
ap.add_argument(
    "--brain",
    choices=["rule", "connectome", "rewired", "random", "baseline"],
    default="rule",
    help="what aims the head: rule = 0.15 deg per pixel (the first version); connectome / rewired "
    "/ random = the pursuit circuit with real / shuffled / random wiring; baseline = proportional",
)
ap.add_argument("--seed", type=int, default=0, help="which shuffled or random wiring")
ap.add_argument(
    "--aim-s",
    type=float,
    default=0.13,
    help="seconds a brain's turn rate is applied per look. 0.13 makes the proportional baseline "
    "move the head 0.8 of the error, the same as the rule's 0.15 deg/px; all brains share it",
)
ap.add_argument(
    "--pan-sign",
    type=int,
    choices=[1, -1],
    default=-1,
    help="-1: a positive head command turns this camera to the RIGHT. Measured 2026-12-05 from a "
    "recorded run: four head steps of +15..+22 deg each moved the scene 40..84 px to the left. "
    "With +1 (the first version) the head turned away from the target every time",
)
ap.add_argument(
    "--record", metavar="DIR", help="save every raw camera frame and every live-view frame there"
)
ap.add_argument(
    "--grab-y",
    type=int,
    default=236,
    help="grab when the object's lower edge is at or below this row (of 240). 205, the first "
    "value, closed the claw about a step short on 2026-12-05 (recorded frames)",
)
ap.add_argument(
    "--grab-width",
    type=int,
    default=55,
    help="and when the object is at least this many columns wide (of 320): about the width of "
    "the 2026-12-05 cylinder one short step past the old grab point",
)
ap.add_argument(
    "--step-in",
    type=float,
    default=0.4,
    help="seconds walked forward just before the grab: the trigger point (object at the lower "
    "edge of the picture) is 3 to 5 cm short of where the claw closes (video of 14:28, 2026-12-05)",
)
ap.add_argument(
    "--grab",
    choices=["pick", "claw"],
    default="pick",
    help="pick: Petoi's own pick skill lowers the arm, closes and lifts. claw: the first "
    "version (open, step in, close, lift), which closed the claw above the object on "
    "2026-12-05 because the arm is never lowered",
)
ap.add_argument(
    "--rounds",
    type=int,
    default=1,
    help="fetch this many times in one go: after a grab the dog holds the object up, puts it "
    "down (Petoi put), backs off and starts again. Each round has its own 40-move cap",
)
ap.add_argument(
    "--aim",
    choices=["body", "head"],
    default="body",
    help="body: the brain's turn command turns the whole dog in short bursts and the head stays "
    "straight, so the object ends up straight ahead, where Petoi's pick reaches. head: the first "
    "version; it grabbed beside the object when the head was turned (2026-12-05)",
)
ap.add_argument(
    "--turn-dps",
    type=float,
    default=130.0,
    help="turn speed of the kvt gait after its 0.15 s dead time, deg/s. From one burst on "
    "2026-12-05 (0.30 s moved the target 106 px, about 20 deg); raise it if the dog overshoots",
)
ap.add_argument("--sim", action="store_true", help="aim at simulated targets, no robot, and exit")
args = ap.parse_args()
DOG, CAM = args.dog, args.cam
DEG_PER_PX = 60 / 320  # the camera's 60 degree view over 320 columns (the rule's comment)
PAN_LIMIT = 40
RUNS = __file__.replace("fetch.py", "runs.jsonl")


def make_brain(name, seed):
    if name == "rule":
        return None
    from flybrain_models.pursuit import ProportionalSteer, PursuitCircuit

    return (
        ProportionalSteer()
        if name == "baseline"
        else PursuitCircuit.from_pack("pursuit", name, seed)
    )


def turn_step(brain, err_px):
    """Degrees the brain wants to turn (+ = left) for a target err_px right of the claw column."""
    if brain is None:
        return -0.15 * err_px
    bearing = math.radians(-err_px * DEG_PER_PX)
    brain.reset()
    step, dt = 0.0, 0.01
    for _ in range(round(args.aim_s / dt)):
        step += math.degrees(brain.step(bearing, dt).turn) * dt
    return step


def aim_step(brain, pan, err_px):
    """New head pan (deg, + = left) for a target err_px right of the claw column."""
    if brain is None:
        step = -0.15 * err_px
    else:
        bearing = math.radians(-err_px * DEG_PER_PX)  # + = left, as the circuit expects
        brain.reset()
        step, dt = 0.0, 0.01
        for _ in range(round(args.aim_s / dt)):
            step += math.degrees(brain.step(bearing, dt).turn) * dt
    return max(-PAN_LIMIT, min(PAN_LIMIT, round(pan + args.pan_sign * step)))


def simulate(n=200, max_steps=12):
    """Head aiming alone: target at a random bearing within +-25 deg, 2 px of camera noise."""
    print(f"{'brain':<11} {'aimed':>6} {'looks':>6} {'final error':>12}")
    for name in ("connectome", "rewired", "random", "baseline", "rule"):
        rng, ok, looks, final = random.Random(1), 0, [], []
        brain = make_brain(name, args.seed)
        for _ in range(n):
            target, pan = rng.uniform(-25, 25), 0  # pan here = camera angle, + = left
            for k in range(1, max_steps + 1):
                err = -(target - pan) / DEG_PER_PX + rng.gauss(0, 2)
                if abs(err) <= X_TOL:
                    break
                pan = args.pan_sign * aim_step(brain, args.pan_sign * pan, err)
            hit = abs(target - pan) / DEG_PER_PX <= X_TOL
            ok += hit
            looks.append(k)
            final.append(abs(target - pan))
        print(f"{name:<11} {ok / n:>6.0%} {sum(looks) / n:>6.1f} {sum(final) / n:>10.1f} deg")


TARGET = "#b4c06a"  # the yellow-green cylinder, hue ~68
# Measured with the arm at 0 (low) and the image turned 180: the claw tips sit at the bottom.
CLAW_X, X_TOL = 200, 30  # image column the object should be centred on to land in the claw
GRAB_Y = args.grab_y  # was 205: object's lower edge at or below this row = within reach
CLAW_OPEN, CLAW_SHUT = 60, -5  # shortcut: claw sign checked by camera only, not by grip force
MAX_MOVES = 40  # shortcut: hard cap instead of edge detection; the dog is on a table

a = build_parser().parse_args(["--watch", "--rotate", "180", "--target-color", TARGET])
view.PAGE = b"""<!doctype html><meta charset=utf-8><title>arm fetch</title>
<body style="margin:0;background:#111;color:#ddd;font:15px system-ui;text-align:center">
<p><b style="color:#7fbf3f">Box</b>: the target. <b style="color:#4af">Blue box</b>: where it
must be to grab it. Top lines: what the dog is doing now.</p>
<img src="/stream" style="width:min(96vw,900px)"></body>"""

state = {"phase": "starting", "doing": "", "moves": 0, "seen": None, "box": None}
log: list[str] = []
stop = threading.Event()


def say(phase, doing=""):
    state.update(phase=phase, doing=doing)
    log.append(f"{time.strftime('%H:%M:%S')} {phase} {doing}")
    print(log[-1], flush=True)


def look(reader):
    """Newest frame -> (overlay image, target box or None)."""
    jpeg, _ = reader.latest()
    if jpeg is None:
        return None, None
    state["jpeg"] = jpeg
    out = {}
    find_colors(jpeg, a, out=out)
    return out.get("overlay"), out.get("box")


def viewer(reader, preview):
    while not stop.is_set():
        img, box = look(reader)
        if img is not None:
            state["box"], state["seen"] = box, time.monotonic() if box else state["seen"]
            d = ImageDraw.Draw(img)
            d.rectangle(
                [CLAW_X - X_TOL, GRAB_Y, CLAW_X + X_TOL, img.height - 1], outline=(68, 170, 255)
            )
            where = "not seen" if box is None else f"x={(box[0] + box[2]) // 2} bottom={box[3]}"
            if args.record:
                n = state["n"] = state.get("n", 0) + 1
                with open(f"{args.record}/raw-{n:05d}.jpg", "wb") as f:
                    f.write(state["jpeg"])
                shot = img.copy()
                ImageDraw.Draw(shot).text(
                    (4, 4), f"{state['phase']} {state['doing']} | {where}", fill=(255, 255, 0)
                )
                shot.save(f"{args.record}/view-{n:05d}.jpg")
            preview.push(
                img,
                box,
                [
                    f"NOW: {state['phase'].upper()}  {state['doing']}",
                    f"target: {where}   moves {state['moves']}/{MAX_MOVES}",
                    *log[-3:],
                ],
            )
        time.sleep(0.1)


def main():
    brain = make_brain(args.brain, args.seed)
    run = {
        "t": time.strftime("%Y-%m-%d %H:%M:%S"),
        "brain": args.brain,
        "seed": args.seed,
        "aim_s": args.aim_s,
        "aim_errors_px": [],
        "end": "stopped",
    }
    t0 = time.monotonic()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    cam = Camera(CAM, FrameReader(), CMD_SAMPLE)
    cam.start()
    preview = view.Preview(8771)
    print("live view:", preview.url, flush=True)
    webbrowser.open(preview.url)
    threading.Thread(target=viewer, args=(cam.reader, preview), daemon=True).start()

    bot = Bittle(open_transport(port=DOG))
    bot.connect(boot_timeout=12.0)

    def cmd(text):
        bot.send(text.encode() + b"\n", echo=text[0], timeout=4)

    # The voice module is on after every boot and starts skills by itself in a noisy room.
    # XAd is what the firmware itself sends to silence it during calibration.
    bot.send(b"XAd\n", echo="X", timeout=3)

    aim = {"pan": 0}

    def burst(gait, secs):
        state["moves"] += 1
        cmd(gait)
        time.sleep(secs)
        cmd("kup")
        cmd(f"i 0 {aim['pan']}")
        time.sleep(0.9)  # let the camera settle before the next look

    try:
        say("standing up", "arm low, claw shut")
        cmd("kup")
        cmd("i 1 0")
        cmd(f"i 2 {CLAW_SHUT}")
        time.sleep(2.5)  # camera exposure + stand
        lost, last_side, pan = 0, "R", 0
        rounds = {"n": 1, "t": time.monotonic()}

        def next_round(end):
            """Log this round; True if another one starts."""
            now = time.monotonic()
            with open(RUNS, "a") as f:
                f.write(
                    json.dumps(
                        {
                            **run,
                            "end": end,
                            "round": rounds["n"],
                            "moves": state["moves"],
                            "seconds": round(now - rounds["t"], 1),
                        }
                    )
                    + "\n"
                )
            if rounds["n"] >= args.rounds or stop.is_set():
                run["logged"] = True
                return False
            rounds.update(n=rounds["n"] + 1, t=now)
            state["moves"] = 0
            run["aim_errors_px"] = []
            return True

        while not stop.is_set():
            if state["moves"] >= MAX_MOVES:
                say("giving up", f"{MAX_MOVES} moves used")
                run["end"] = "gave up"
                if next_round("gave up"):
                    continue
                break
            box = state["box"]
            if box is None:
                lost += 1
                if lost > 8:
                    say("searching", f"turning {last_side} to look")
                    burst(f"kvt{last_side}", 0.6)
                    lost = 0
                time.sleep(0.2)
                continue
            lost = 0
            cx, bottom = (box[0] + box[2]) / 2, box[3]
            err = cx - CLAW_X  # + = target is to the right of the claw
            wide = box[2] - box[0]
            if bottom >= GRAB_Y and wide >= args.grab_width and abs(err) <= X_TOL:
                if args.grab == "pick":
                    say("grabbing", f"Petoi pick (object {wide}px wide, bottom {bottom})")
                    cmd(f"i 0 {pan}")
                    if args.step_in > 0:  # the pick closed 3 to 5 cm short (video of 14:28)
                        say("grabbing", f"step in {args.step_in:.2f}s")
                        burst("kwkF", args.step_in)
                    bot.send(
                        b"kpick\n", echo="k", timeout=15
                    )  # pickF walks off; pick stays in place
                    time.sleep(7)
                    run["end"] = "grab sequence done"
                    say("done", "pick finished - is the cylinder in the claw?")
                    time.sleep(4)
                    if next_round("grab sequence done"):
                        say("round over", "putting it down, backing off")
                        bot.send(b"kput\n", echo="k", timeout=15)
                        time.sleep(6)
                        cmd("kup")
                        burst("kbk", 1.2)
                        pan = aim["pan"] = 0
                        cmd("i 0 0")
                        continue
                    break
                say("grabbing", f"open claw (object {wide}px wide, bottom {bottom})")
                cmd(f"i 2 {CLAW_OPEN}")
                time.sleep(1.0)
                say("grabbing", "small step in")
                burst("kwkF", args.step_in)
                for _ in range(3):  # the step in shifts the dog: line the claw up again
                    box = state["box"]
                    if box is None:
                        break
                    err = (box[0] + box[2]) / 2 - CLAW_X
                    if abs(err) <= X_TOL:
                        break
                    pan = aim["pan"] = aim_step(brain, pan, err)
                    say("grabbing", f"re-aim to {pan} deg: target {err:+.0f}px off")
                    cmd(f"i 0 {pan}")
                    time.sleep(0.8)
                say("grabbing", "close claw")
                cmd(f"i 2 {CLAW_SHUT}")
                time.sleep(1.2)
                say("grabbing", "lift")
                cmd("i 1 60")
                time.sleep(1.5)
                run["end"] = "grab sequence done"
                say("done", "lifted - is the cylinder in the claw?")
                time.sleep(4)
                break
            if abs(err) > X_TOL and args.aim == "body":
                last_side = "L" if err < 0 else "R"
                want = turn_step(brain, err)  # + = left
                # Run of 14:30 on 2026-12-05: sixteen 0.15 s bursts did not turn the dog at all,
                # one 0.30 s burst moved the target 106 px (about 20 deg). So: dead time + rate.
                secs = max(0.24, min(0.5, 0.15 + abs(want) / args.turn_dps))
                side = "L" if want > 0 else "R"
                run["aim_errors_px"].append(round(err))
                say(
                    f"turning body [{args.brain}]",
                    f"{'left' if side == 'L' else 'right'} {secs:.2f}s: target {err:+.0f}px off",
                )
                burst(f"kvt{side}", secs)
                continue
            if abs(err) > X_TOL:
                last_side = "R" if err * -args.pan_sign > 0 else "L"  # same correction as the head
                if abs(pan) >= 35:  # head turned far: turn the body that way, head back to centre
                    left = pan * args.pan_sign > 0  # which way the camera is looking
                    say("turning body", f"{'left' if left else 'right'}, head was at {pan} deg")
                    burst("kvtL" if left else "kvtR", 0.4)
                    pan = aim["pan"] = 0
                    cmd("i 0 0")
                else:  # positive pan = head left; 0.15 deg/px is a bit under the 60deg/320px fov
                    pan = aim["pan"] = aim_step(brain, pan, err)
                    state["moves"] += 1
                    run["aim_errors_px"].append(round(err))
                    say(f"aiming head [{args.brain}]", f"to {pan} deg: target {err:+.0f}px off")
                    cmd(f"i 0 {pan}")
                    time.sleep(0.8)
                continue
            else:
                near = GRAB_Y - bottom < 40
                say(
                    "walking",
                    f"forward: bottom {bottom}/{GRAB_Y}, width {wide}/{args.grab_width}px",
                )
                burst("kwkF", 0.3 if near else 0.8)
    finally:
        stop.set()
        if not run.pop("logged", False):
            run.update(moves=state["moves"], seconds=round(time.monotonic() - t0, 1))
            with open(RUNS, "a") as f:
                f.write(json.dumps(run) + "\n")
        say("resting", "")
        cmd("i 1 0")
        time.sleep(0.5)
        bot.close(rest=True)
        cam.stop()


if __name__ == "__main__":
    simulate() if args.sim else main()
