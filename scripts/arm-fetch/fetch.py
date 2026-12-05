"""Fetch a colored object with the arm: live view at http://127.0.0.1:8771/ with what the dog sees and
what it is trying to do. Aim at the colored blob (--brain: the fly's pursuit circuit with real,
shuffled or random wiring, a proportional baseline, or the first hand rule), walk in short bursts until it sits between
the claw tips (bottom of the image), then open claw, lower, close, lift.

uv run python scripts/arm-fetch/fetch.py [--dog PORT] [--cam PORT]   # Ctrl-C stops and rests it
uv run python scripts/arm-fetch/fetch.py --brain connectome          # the fly circuit aims the head
uv run python scripts/arm-fetch/fetch.py --sim                       # aiming only, no robot: all brains
uv run python scripts/arm-fetch/fetch.py --fly     # every decision by a fly circuit (see below)

Fly circuits (FlyWire connectome packs), each with --seed'd shuffled / random wiring as controls:
  --brain   pursuit circuit (LC10a -> AOTU019/025 -> DNa02) aims the head or body
  --strike  looming circuit (LC4, LPLC2 -> giant fibre) decides when to grab
  --search  compass ring (central complex) holds the dog's heading (IMU yaw as its cue) and
            the target's direction in that frame, so a lost target is searched for that way
STOP on the live page (or s / space / Esc; Ctrl-C in the terminal does the same): no further
command is sent, the dog stands, straightens the head, lowers the arm, shuts the claw and rests.
Dopamine buttons on the live page (or keys r / p). They act on the target and on what the dog
did in the last few seconds: reward raises the target's valence (and the pursuit circuit's
arousal) and the vigor of the recent action (longer walks toward it, stronger turns, earlier
grab); punish lowers them, and a punished target is aversive: the dog turns away and does not
grab it. Nothing is saved: every run starts neutral.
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
FLY = ["connectome", "rewired", "random"]
ap.add_argument(
    "--strike",
    choices=["rule", *FLY, "baseline"],
    default="rule",
    help="what decides to grab: rule = --grab-y and --grab-width; connectome / rewired / random = "
    "the looming circuit (fires on a fast-growing object); baseline = a proximity threshold",
)
ap.add_argument(
    "--loom-speedup",
    type=float,
    default=10.0,
    help="the looming circuit is fitted on a hand rushing at the robot (about 5 proximity units/s); "
    "a walking approach is 15x slower and never fires it. Frames are fed this many times faster. "
    "ASSUMED; 10 makes the real wiring fire at 17.8 %% of the picture width (simulated walk), "
    "where the 2026-12-05 grabs happened (17 %%)",
)
ap.add_argument(
    "--search",
    choices=["side", *FLY, "gyro"],
    default="side",
    help="how a lost target is searched for: side = turn toward where it was last seen in the "
    "picture; connectome / rewired / random = the compass ring tracks the dog's heading (IMU yaw "
    "as its landmark cue, as in fly-compass: the ring cannot dead-reckon on its own, see "
    "compass_benchmark.json) and the dog turns back to where the target was in that frame; "
    "gyro = the same with a plain integrator",
)
ap.add_argument(
    "--yaw-sign",
    type=int,
    choices=[1, -1],
    default=-1,
    help="-1: this robot's firmware yaw grows clockwise (measured in flybrain-edge NOTES.md, "
    "2026-11-11; fly-compass uses the same). Only --search reads the yaw",
)
ap.add_argument(
    "--arousal",
    choices=["fixed", "dopamine"],
    default="fixed",
    help="fixed: the pursuit circuit runs at full arousal (as before). dopamine: arousal = "
    "0.9 + 0.1 * valence: neutral aims at 80 %% of full strength, a fully rewarded target at "
    "100 %%. (Below about 0.6 the fitted pursuit circuit turns the wrong way, so it stays above.)",
)
ap.add_argument(
    "--fly",
    action="store_true",
    help="shorthand: --brain connectome --strike connectome --search connectome --arousal dopamine",
)
ap.add_argument("--sim", action="store_true", help="aim at simulated targets, no robot, and exit")
args = ap.parse_args()
if args.fly:
    args.brain = args.strike = args.search = "connectome"
    args.arousal = "dopamine"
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


def turn_step(brain, err_px, arousal=1.0):
    """Degrees the brain wants to turn (+ = left) for a target err_px right of the claw column.
    To turn AWAY from a target, pass the mirrored error (-err_px)."""
    if brain is None:
        return -0.15 * err_px
    bearing = math.radians(-err_px * DEG_PER_PX)
    brain.reset()
    step, dt = 0.0, 0.01
    for _ in range(round(args.aim_s / dt)):
        step += math.degrees(brain.step(bearing, dt, arousal=arousal).turn) * dt
    return step


def aim_step(brain, pan, err_px, arousal=1.0):
    """New head pan (deg, + = left) for a target err_px right of the claw column."""
    if brain is None:
        step = -0.15 * err_px
    else:
        bearing = math.radians(-err_px * DEG_PER_PX)  # + = left, as the circuit expects
        brain.reset()
        step, dt = 0.0, 0.01
        for _ in range(round(args.aim_s / dt)):
            step += math.degrees(brain.step(bearing, dt, arousal=arousal).turn) * dt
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


W_FAR, W_NEAR = 0.05, 0.22  # box width (share of the picture) mapped to proximity 0 and 1
LOOM_SMOOTH_S = 0.3  # low-pass on the box width before the looming circuit


def make_loom(name, seed):
    if name == "rule":
        return None
    from flybrain_models.escape import EscapeCircuit, ProximityThreshold

    return (
        ProximityThreshold()
        if name == "baseline"
        else EscapeCircuit.from_pack("escape", name, seed)
    )


def loom_inputs(width, err_px):
    """(left, right) proximity for the looming circuit: a target to one side reaches that
    side's LC4/LPLC2 more (as fly-snap's controller)."""
    prox = min(1.0, max(0.0, (width - W_FAR) / (W_NEAR - W_FAR)))
    b = math.radians(-err_px * DEG_PER_PX)  # + = left
    half = math.radians(30)
    return (
        prox * (1.0 if b >= 0 else max(0.0, 1 + b / half)),
        prox * (1.0 if b <= 0 else max(0.0, 1 - b / half)),
    )


def simulate_strike():
    """Walking approach as on the robot: 0.8 s bursts (box grows), 1.5 s still, 10 frames/s,
    3 px of box jitter, the same low-pass as on the robot."""
    print(f"\n{'strike':<11} fires in / at width (share of picture; grabs happened at 0.17)")
    for name in [*FLY, "baseline"]:
        for seed in [0] if name in ("connectome", "baseline") else [0, 1]:
            rng, hits = random.Random(3), []
            for _ in range(20):
                m, w, sm, fired = make_loom(name, seed), 0.05, 0.05, None
                while w < 0.26 and fired is None:
                    for k in range(23):
                        w += 0.004 if k < 8 else 0.0
                        sm += 0.1 / (LOOM_SMOOTH_S + 0.1) * (w + rng.gauss(0, 3 / 320) - sm)
                        out = m.step(*loom_inputs(sm, 0), 0.1 / args.loom_speedup)
                        if out.trigger and fired is None:
                            fired = w
                hits += [] if fired is None else [fired]
            hits.sort()
            where = f"earliest {hits[0]:.3f}, median {hits[len(hits) // 2]:.3f}" if hits else ""
            print(f"{name + str(seed):<11} {len(hits):>2}/20 approaches  {where}")


def simulate_search():
    """IMU-like yaw at 10 Hz (rate and the yaw as cue, as on the robot): turn left 60 deg, hold
    2 s, turn right 90 deg, hold 2 s. Heading error at the end of each part."""
    print(f"\n{'search':<11} heading error (deg) after: left 60, hold, right 90, hold")
    for name in [*FLY, "gyro"]:
        c, yaw, errs = make_compass(name, args.seed), 0.0, []
        c.reset(0.0)
        for rate, secs in [(120, 0.5), (0, 2.0), (-180, 0.5), (0, 2.0)]:
            for _ in range(round(secs / 0.1)):
                yaw += rate * 0.1
                cue = math.radians(wrap_deg(yaw))
                heading = math.degrees(c.step(math.radians(rate), 0.1, cue_rad=cue))
            errs.append(abs(wrap_deg(heading - yaw)))
        print(f"{name:<11} {' '.join(f'{e:5.1f}' for e in errs)}")


def make_compass(name, seed):
    if name == "side":
        return None
    from flybrain_models.compass import GyroIntegrator, RingAttractor

    return (
        GyroIntegrator()
        if name == "gyro"
        else RingAttractor.from_pack("central_complex", name, seed)
    )


def wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0


AVOID_BELOW = -0.3  # valence under this: the target is aversive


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
<p><button onclick="fetch('/reward',{method:'POST'})" style="font:18px system-ui;padding:8px 18px;
background:#2a6;color:#fff;border:0;border-radius:6px">Good: dopamine (r)</button>
<button onclick="fetch('/punish',{method:'POST'})" style="font:18px system-ui;padding:8px 18px;
background:#b33;color:#fff;border:0;border-radius:6px">Bad: avoid it (p)</button></p>
<p><button onclick="fetch('/stop',{method:'POST'})" style="font:bold 22px system-ui;padding:12px 60px;
background:#e00;color:#fff;border:0;border-radius:6px">STOP (s, space or Esc)</button></p>
<img src="/stream" style="width:min(96vw,900px)">
<script>onkeydown=e=>{if(e.repeat)return;const k={r:'reward',p:'punish',s:'stop',' ':'stop',Escape:'stop'}[e.key];
if(k){e.preventDefault();fetch('/'+k,{method:'POST'})}}</script></body>"""

state = {"phase": "starting", "doing": "", "moves": 0, "seen": None, "box": None, "loom": None}
memory = {}  # target colour -> valence; starts neutral on every run (nothing is saved)
# What dopamine acts on besides the target: how hard the dog does each kind of action.
# 1 = as tuned; reward within a few seconds of an action raises it, punishment lowers it.
vigor = {"turn": 1.0, "walk": 1.0, "grab": 1.0}
recent: list[tuple[float, str]] = []  # (time, action) of the last moves: the eligibility trace
TRACE_S, VIGOR_STEP, VIGOR_MIN, VIGOR_MAX = 3.0, 0.3, 0.5, 1.6


def did(action):
    recent.append((time.monotonic(), action))
    del recent[:-20]


def eligibility(now):
    """How much each action is to credit or blame: 1 just after it, fading over TRACE_S."""
    e = dict.fromkeys(vigor, 0.0)
    for t, action in recent:
        e[action] = max(e[action], math.exp(-(now - t) / TRACE_S))
    return e


fly = {"loom_drive": 0.0, "loom_t": -1e9, "heading": 0.0, "target_heading": None, "events": []}


def valence():
    return memory.get(TARGET, 0.0)


def dopamine(good):
    """Reward (PAM-like) pulls the target's valence toward +1, punishment (PPL1-like) toward -1;
    a punishment from neutral makes the target aversive at once. Both also act on what the dog
    just did (three-factor rule: change = dopamine x eligibility): a reward while it walks up
    to the target makes the next walks longer, one after a turn makes turns stronger, one after
    a grab makes it grab sooner; a punishment does the opposite."""
    v = valence()
    v = v + 0.4 * (1 - v) if good else v - 0.6 * (1 + v)
    memory[TARGET] = round(v, 3)
    for action, e in eligibility(time.monotonic()).items():
        step = VIGOR_STEP * e * (1 if good else -1)
        vigor[action] = round(min(VIGOR_MAX, max(VIGOR_MIN, vigor[action] + step)), 2)
    fly["width"] = None  # a jump in grab vigor must not look like a loom: start afresh
    fly["events"].append(
        {
            "t": time.strftime("%H:%M:%S"),
            "good": good,
            "phase": state["phase"],
            "valence": memory[TARGET],
            "vigor": dict(vigor),
        }
    )
    say(
        "dopamine" if good else "punished",
        f"valence {memory[TARGET]:+.2f}  " + "  ".join(f"{k} x{v:.2f}" for k, v in vigor.items()),
    )


def arousal():
    return 1.0 if args.arousal == "fixed" else min(1.0, max(0.8, 0.9 + 0.1 * valence()))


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


def viewer(reader, preview, loom):
    last = time.monotonic()
    while not stop.is_set():
        img, box = look(reader)
        if img is not None:
            state["box"], state["seen"] = box, time.monotonic() if box else state["seen"]
            now, dt, last = time.monotonic(), time.monotonic() - last, time.monotonic()
            if loom is not None and (box is None or fly.get("turning")):
                # No target, or the dog itself is turning (the picture swings): no looming input,
                # and start afresh afterwards so the reappearing box is not a sudden loom.
                fly["width"] = None
                fly["loom_drive"] = 0.0
            elif loom is not None:  # the looming circuit sees every frame, sped up (--loom-speedup)
                # grab vigor: after a rewarded grab the same object counts as larger
                width = (box[2] - box[0]) / img.width * vigor["grab"]
                if fly.get("width") is None:
                    loom.reset()
                    fly["width"] = width
                # 3 px of box jitter, sped up 10x, is a faster loom than a hand: without this the
                # circuit fired at 37 px on the robot (2026-12-05 14:55). 0.3 s low-pass.
                fly["width"] += dt / (LOOM_SMOOTH_S + dt) * (width - fly["width"])
                err = (box[0] + box[2]) / 2 - CLAW_X
                out = loom.step(*loom_inputs(fly["width"], err), dt / args.loom_speedup)
                fly["loom_drive"] = out.drive / out.threshold if out.threshold else 0.0
                if out.trigger or fly["loom_drive"] >= 1.0:
                    fly["loom_t"] = now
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
                    f"valence {valence():+.2f}  "
                    + " ".join(f"{k} x{v:.2f}" for k, v in vigor.items())
                    + f"  arousal {arousal():.2f}  "
                    f"loom {fly['loom_drive']:.2f}  heading {fly['heading']:+.0f}"
                    + (
                        ""
                        if fly["target_heading"] is None
                        else f"  target remembered at {fly['target_heading']:+.0f} deg"
                    ),
                    *log[-3:],
                ],
            )
        time.sleep(0.1)


def main():
    brain = make_brain(args.brain, args.seed)
    loom = make_loom(args.strike, args.seed)
    compass = make_compass(args.search, args.seed)
    run = {
        "t": time.strftime("%Y-%m-%d %H:%M:%S"),
        "brain": args.brain,
        "strike": args.strike,
        "search": args.search,
        "arousal": args.arousal,
        "valence_start": valence(),
        "seed": args.seed,
        "aim_s": args.aim_s,
        "aim_errors_px": [],
        "end": "stopped",
    }
    t0 = time.monotonic()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    cam = Camera(CAM, FrameReader(), CMD_SAMPLE)
    cam.start()
    preview = view.Preview(
        8771,
        actions={
            "reward": lambda: dopamine(True),
            "punish": lambda: dopamine(False),
            "stop": lambda: (fly.update(stopped=True), stop.set()),
        },
    )
    print("live view:", preview.url, flush=True)
    webbrowser.open(preview.url)
    threading.Thread(target=viewer, args=(cam.reader, preview, loom), daemon=True).start()

    bot = Bittle(open_transport(port=DOG), yaw_sign=args.yaw_sign)
    bot.connect(boot_timeout=12.0)

    def cmd(text, timeout=4, force=False):
        if stop.is_set() and not force:  # Stop pressed: nothing more goes out except the reset
            return
        bot.send(text.encode() + b"\n", echo=text[0], timeout=timeout)

    nap = stop.wait  # a sleep that ends at once when Stop is pressed

    # The voice module is on after every boot and starts skills by itself in a noisy room.
    # XAd is what the firmware itself sends to silence it during calibration.
    bot.send(b"XAd\n", echo="X", timeout=3)

    aim = {"pan": 0}

    def compass_loop():
        """Feed the compass ring the turning rate from the IMU's yaw (the firmware prints no raw
        gyro rate) and the yaw itself as its landmark cue, as fly-compass does."""
        prev = yaw0 = None
        while not stop.is_set():
            s = bot.latest_sample  # a property
            if s is not None and (prev is None or s.t > prev.t):
                yaw0 = s.yaw_deg if yaw0 is None else yaw0
                cue = math.radians(wrap_deg(s.yaw_deg - yaw0))  # + = left, 0 = start heading
                if prev is not None:
                    dt = s.t - prev.t
                    omega = math.radians(wrap_deg(s.yaw_deg - prev.yaw_deg)) / dt  # + = left
                    if dt < 1.0:
                        fly["heading"] = math.degrees(compass.step(omega, dt, cue_rad=cue))
                prev = s
            time.sleep(0.02)

    if compass is not None:
        compass.reset(0.0)
        bot.poll_imu(10.0)
        threading.Thread(target=compass_loop, daemon=True).start()

    def remember(err):
        """Where the target is in the compass frame: heading + camera direction + bearing."""
        if compass is not None:
            cam_deg = args.pan_sign * aim["pan"]  # the camera's angle, + = left
            fly["target_heading"] = wrap_deg(fly["heading"] + cam_deg - err * DEG_PER_PX)

    def burst(gait, secs):
        state["moves"] += 1
        fly["turning"] = gait.startswith("kvt")
        action = "turn" if fly["turning"] else "walk" if gait == "kwkF" else None
        if action:  # dopamine-learned vigor; capped: the dog is on a table
            secs = min(1.0, secs * vigor[action])
            did(action)
        cmd(gait)
        nap(secs)
        cmd("kup")
        cmd(f"i 0 {aim['pan']}")
        nap(0.9)  # let the camera settle before the next look
        fly["turning"] = False

    try:
        say("standing up", "arm low, claw shut")
        cmd("kup")
        cmd("i 1 0")
        cmd(f"i 2 {CLAW_SHUT}")
        nap(2.5)  # camera exposure + stand
        lost, last_side, pan, away = 0, "R", 0, None
        rounds = {"n": 1, "t": time.monotonic()}

        def next_round(end):
            """Log this round; True if another one starts."""
            now = time.monotonic()
            end = "stopped" if fly.get("stopped") else end  # Stop cut this round short
            with open(RUNS, "a") as f:
                f.write(
                    json.dumps(
                        {
                            **run,
                            "end": end,
                            "round": rounds["n"],
                            "moves": state["moves"],
                            "seconds": round(now - rounds["t"], 1),
                            "dopamine": fly["events"],
                            "valence_end": valence(),
                            "vigor_end": dict(vigor),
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
            fly["events"] = []
            return True

        while not stop.is_set():
            if state["moves"] >= MAX_MOVES:
                say("giving up", f"{MAX_MOVES} moves used")
                run["end"] = "gave up"
                if next_round("gave up"):
                    continue
                break
            box = state["box"]
            avoid = valence() < AVOID_BELOW
            if not avoid:
                away = None
            if box is None:
                lost += 1
                if lost > 8 and avoid:
                    say("avoided", "the aversive target is out of sight")
                    run["end"] = "avoided"
                    away = None
                    if next_round("avoided"):
                        lost = 0
                        continue
                    break
                if lost > 8:
                    side, secs = last_side, 0.6
                    if fly["target_heading"] is not None:
                        want = wrap_deg(fly["target_heading"] - fly["heading"])  # + = left
                        if abs(want) > 10:  # nearly ahead and still unseen: fall back to side
                            side = "L" if want > 0 else "R"
                            secs = max(0.24, min(0.6, 0.15 + abs(want) / args.turn_dps))
                        say(
                            f"searching [{args.search}]",
                            f"remembered {want:+.0f} deg: turning {side}",
                        )
                    else:
                        say("searching", f"turning {last_side} to look")
                    burst(f"kvt{side}", secs)
                    lost = 0
                nap(0.2)
                continue
            lost = 0
            cx, bottom = (box[0] + box[2]) / 2, box[3]
            err = cx - CLAW_X  # + = target is to the right of the claw
            wide = box[2] - box[0]
            remember(err)
            if avoid:  # punished: turn away from it, and back off if it is close
                if wide >= 0.6 * args.grab_width:
                    say("avoiding", f"backing off ({wide}px wide, valence {valence():+.2f})")
                    burst("kbk", 0.8)
                else:
                    # Mirrored target: the brain turns away. The first choice is kept until the
                    # target is out of sight: choosing anew each look, the dog wobbled left and
                    # right in place (robot run of 14:57 on 2026-12-05).
                    if away is None:
                        away = "L" if turn_step(brain, -err, arousal()) > 0 else "R"
                    side, want = away, 20.0
                    say("avoiding", f"turning {'left' if side == 'L' else 'right'} away from it")
                    burst(f"kvt{side}", max(0.3, min(0.6, 0.15 + abs(want) / args.turn_dps)))
                continue
            if loom is None:
                ready = bottom >= GRAB_Y and wide * vigor["grab"] >= args.grab_width
            else:  # the looming circuit fired (or is above threshold) in the last 6 s
                ready = time.monotonic() - fly["loom_t"] < 6.0
            if ready and abs(err) <= X_TOL:
                did("grab")
                if args.grab == "pick":
                    say(
                        "grabbing",
                        f"Petoi pick [{args.strike}] (object {wide}px wide, bottom {bottom})",
                    )
                    cmd(f"i 0 {pan}")
                    if args.step_in > 0:  # the pick closed 3 to 5 cm short (video of 14:28)
                        say("grabbing", f"step in {args.step_in:.2f}s")
                        burst("kwkF", args.step_in)
                    cmd("kpick", timeout=15)  # pickF walks off; pick stays in place
                    nap(7)
                    run["end"] = "grab sequence done"
                    fly["loom_t"] = -1e9  # the next round needs a new loom
                    say("done", "pick finished - is the cylinder in the claw?")
                    nap(4)
                    if next_round("grab sequence done"):
                        say("round over", "putting it down, backing off")
                        cmd("kput", timeout=15)
                        nap(6)
                        cmd("kup")
                        burst("kbk", 1.2)
                        pan = aim["pan"] = 0
                        cmd("i 0 0")
                        continue
                    break
                say("grabbing", f"open claw (object {wide}px wide, bottom {bottom})")
                cmd(f"i 2 {CLAW_OPEN}")
                nap(1.0)
                say("grabbing", "small step in")
                burst("kwkF", args.step_in)
                for _ in range(3):  # the step in shifts the dog: line the claw up again
                    box = state["box"]
                    if box is None:
                        break
                    err = (box[0] + box[2]) / 2 - CLAW_X
                    if abs(err) <= X_TOL:
                        break
                    pan = aim["pan"] = aim_step(brain, pan, err, arousal())
                    say("grabbing", f"re-aim to {pan} deg: target {err:+.0f}px off")
                    cmd(f"i 0 {pan}")
                    nap(0.8)
                say("grabbing", "close claw")
                cmd(f"i 2 {CLAW_SHUT}")
                nap(1.2)
                say("grabbing", "lift")
                cmd("i 1 60")
                nap(1.5)
                run["end"] = "grab sequence done"
                fly["loom_t"] = -1e9  # the next round needs a new loom
                say("done", "lifted - is the cylinder in the claw?")
                nap(4)
                break
            if abs(err) > X_TOL and args.aim == "body":
                last_side = "L" if err < 0 else "R"
                want = turn_step(brain, err, arousal())  # + = left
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
                    pan = aim["pan"] = aim_step(brain, pan, err, arousal())
                    did("turn")
                    state["moves"] += 1
                    run["aim_errors_px"].append(round(err))
                    say(f"aiming head [{args.brain}]", f"to {pan} deg: target {err:+.0f}px off")
                    cmd(f"i 0 {pan}")
                    nap(0.8)
                continue
            else:
                near = GRAB_Y - bottom < 40
                say(
                    "walking",
                    f"forward: bottom {bottom}/{GRAB_Y}, width {wide}/{args.grab_width}px"
                    + ("" if loom is None else f", loom {fly['loom_drive']:.2f}"),
                )
                burst("kwkF", 0.3 if near else 0.8)
    finally:
        stop.set()
        if not run.pop("logged", False):
            run.update(
                moves=state["moves"],
                seconds=round(time.monotonic() - t0, 1),
                dopamine=fly["events"],
                valence_end=valence(),
                vigor_end=dict(vigor),
            )
            with open(RUNS, "a") as f:
                f.write(json.dumps(run) + "\n")
        say("resting", "stopped by the Stop button" if fly.get("stopped") else "")
        cmd("kup", force=True)  # ends a gait or a pick that is still playing
        cmd(f"i 0 0 1 0 2 {CLAW_SHUT}", force=True)  # head straight, arm low, claw shut
        time.sleep(0.5)
        bot.close(rest=True)
        cam.stop()


if __name__ == "__main__":
    if args.sim:
        simulate()
        simulate_strike()
        simulate_search()
    else:
        main()
