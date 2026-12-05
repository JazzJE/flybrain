"""Fetch a colored object with the arm: live view at http://127.0.0.1:8771/ with what the dog sees and
what it is trying to do. Aim at the colored blob, walk in short bursts until it sits between
the claw tips (bottom of the image), then open claw, lower, close, lift.

uv run python scripts/arm-fetch/fetch.py [--dog PORT] [--cam PORT]   # Ctrl-C stops and rests it

Tried on a Bittle X+Arm (B10_250622) on a table, 2026-12-05, with a XIAO ESP32-S3 Sense camera
riding on the arm, mounted upside down. Body turns alone overshot; head aiming is untested.
"""

import argparse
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
args = ap.parse_args()
DOG, CAM = args.dog, args.cam
TARGET = "#b4c06a"  # the yellow-green cylinder, hue ~68
# Measured with the arm at 0 (low) and the image turned 180: the claw tips sit at the bottom.
CLAW_X, X_TOL = 200, 30  # image column the object should be centred on to land in the claw
GRAB_Y = 205  # object's lower edge at or below this row = within reach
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
        while not stop.is_set():
            if state["moves"] >= MAX_MOVES:
                say("giving up", f"{MAX_MOVES} moves used")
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
            if bottom >= GRAB_Y and abs(err) <= X_TOL:
                say("grabbing", "open claw")
                cmd(f"i 2 {CLAW_OPEN}")
                time.sleep(1.0)
                say("grabbing", "small step in")
                burst("kwkF", 0.35)
                say("grabbing", "close claw")
                cmd(f"i 2 {CLAW_SHUT}")
                time.sleep(1.2)
                say("grabbing", "lift")
                cmd("i 1 60")
                time.sleep(1.5)
                say("done", "lifted - is the cylinder in the claw?")
                time.sleep(4)
                break
            if abs(err) > X_TOL:
                last_side = "R" if err > 0 else "L"
                if abs(pan) >= 35:  # head turned far: turn the body that way, head back to centre
                    say("turning body", f"{'right' if pan < 0 else 'left'}, head was at {pan} deg")
                    burst("kvtR" if pan < 0 else "kvtL", 0.4)
                    pan = aim["pan"] = 0
                    cmd("i 0 0")
                else:  # positive pan = head left; 0.15 deg/px is a bit under the 60deg/320px fov
                    pan = aim["pan"] = max(-40, min(40, round(pan - 0.15 * err)))
                    state["moves"] += 1
                    say("aiming head", f"to {pan} deg: target {err:+.0f}px off")
                    cmd(f"i 0 {pan}")
                    time.sleep(0.8)
                continue
            else:
                say("walking", f"forward: target {GRAB_Y - bottom:.0f}px short")
                burst("kwkF", 0.4 if GRAB_Y - bottom < 40 else 0.8)
    finally:
        stop.set()
        say("resting", "")
        cmd("i 1 0")
        time.sleep(0.5)
        bot.close(rest=True)
        cam.stop()


if __name__ == "__main__":
    main()
