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
Dopamine buttons on the live page (or keys r / p): a pulse of reward or punishment reaches the
synapses of the running connectome circuits (class Plastic). Synapses used in the last seconds
are strengthened by reward and weakened by punishment, so a reward while the dog pursues makes
the pursuit circuit turn harder and the looming circuit fire sooner; punishments weaken them
until the dog no longer turns to the target or grabs it. Nothing is saved between runs, and
rules and baselines (no synapses) do not learn.
"""

import argparse
import json
import math
import os
import random
import signal
import threading
import time
import webbrowser

import numpy as np
from dog_follow import view
from dog_follow.camera import CMD_SAMPLE, Camera, FrameReader
from dog_follow.cli import build_parser
from dog_follow.vision import find_colors
from flybrain_edge.bittle import Bittle, open_transport
from PIL import Image, ImageDraw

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
    default=100,
    help="grab when the object's lower edge is at or below this row (of 240). 100 since the "
    "camera was re-taped on 2026-12-05 about 15:00: standing, the shut claw now covers the "
    "picture below row 110, so an object in reach ends there. Before the re-tape the claw tips "
    "sat at the bottom edge and this was 236 (205, the first value, closed a step short)",
)
ap.add_argument(
    "--rotate",
    type=int,
    choices=[0, 180],
    default=0,
    help="turn the camera picture by this much. 0 since the re-tape of 2026-12-05 about 15:00 "
    "(the picture is upright as it comes); 180 before it. Check the live view: the claw "
    "must be at the bottom",
)
ap.add_argument(
    "--claw-x",
    type=int,
    default=130,
    help="picture column (of 320) where the shut claw's tip is: the object is centred on it. "
    "130 since the re-tape (standing photo, 15:13); 200 before it. Re-measure after re-taping",
)
ap.add_argument(
    "--grab-width",
    type=int,
    default=50,
    help="and when the object is at least this many columns wide (of 320): about the width of "
    "the 2026-12-05 cylinder one short step past the old grab point",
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
    "--circuit-only",
    action="store_true",
    help="only the looming circuit may start the grab (no start on size alone): for comparing "
    "connectome with rewired / random",
)
ap.add_argument("--avoid", default="#cf8659", help="hex colour the dog must never walk into")
ap.add_argument("--sit-first", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument(
    "--gait",
    default="kcrF",
    help="forward gait for the approach and the grab: kcrF crawl (slow, steadier picture) or kwkF",
)
ap.add_argument(
    "--walk-s", type=float, default=6.0, help="longest unbroken walk, s (3 was right for kwkF)"
)
ap.add_argument(
    "--turn-sign",
    type=int,
    default=-1,
    choices=[1, -1],
    help="-1: a target right of the claw needs kvtL. Measured 2026-12-05 15:20: kvtR moved the "
    "target right in the picture 2 of 2 times, kvtL left 2 of 2, and the 15:13 run's right "
    "turns took the error from 45 to 177 px",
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
    "--fly",
    action="store_true",
    help="shorthand: --brain connectome --strike connectome --search connectome",
)
ap.add_argument("--sim", action="store_true", help="aim at simulated targets, no robot, and exit")
args = ap.parse_args()
if args.fly:
    args.brain = args.strike = args.search = "connectome"
DOG, CAM = args.dog, args.cam
DEG_PER_PX = 60 / 320  # the camera's 60 degree view over 320 columns (the rule's comment)
PAN_LIMIT = 40
RUNS = __file__.replace("fetch.py", "runs.jsonl")


TRACE_S = 3.0  # how long a synapse stays eligible after it was used (wall-clock seconds)
ETA, GAIN_MIN, GAIN_MAX = 0.2, 0.2, 1.25  # learning rate; a synapse stays within these x its count


class Plastic:
    """Dopamine-gated plasticity on a connectome circuit's own synapses (three-factor rule).

    Each synapse onto an output neuron keeps an eligibility trace, fading over TRACE_S:
    presynaptic rate x how much that output neuron carried the command just given x the
    synapse's sign. It is positive where the synapse pushed the command the way it went. A
    dopamine pulse (+1 reward, -1 punishment) multiplies each synapse by 1 + ETA * dopamine * e,
    with e = trace / (|trace| + the median |trace|): reward strengthens what drove the behaviour
    and weakens what opposed it; punishment does the reverse. Signs never flip (Dale's law) and
    no synapse is created. ASSUMED, not from the connectome: the rule itself and its three
    constants; the fly's dopamine acts mainly in the mushroom body, which this repo has no
    circuit pack for."""

    def __init__(self, circuit):
        self.c, self.W0 = circuit, circuit._W.copy()
        # Plastic: the synapses onto the circuit's output neurons (DNa02 for pursuit, the giant
        # fibres for looming), as dopamine in the fly acts on the synapses onto the mushroom
        # body's output neurons. Letting every active synapse learn also strengthened the drive
        # onto inhibitory cells: rewards made the looming circuit fire LATER (simulated).
        self.pursuit = pursuit = not hasattr(circuit, "_gf")  # looming has giant fibres
        self.out = out = np.asarray(circuit._dn if pursuit else circuit._gf)
        self.mask = np.zeros_like(self.W0, dtype=bool)
        self.mask[out] = self.W0[out] != 0
        circuit.reset()  # the output neurons' rates with nothing in view: the baseline
        circuit.step(None, 0.5) if pursuit else circuit.step(0.0, 0.0, 0.5)
        self.rest = circuit.r.copy()
        circuit.reset()
        self.E, self.t = np.zeros_like(self.W0), None  # no trace yet

    def trace(self, now=None):
        """Call after the circuit was stepped: note which synapses are in use."""
        now = time.monotonic() if now is None else now
        keep = 0.0 if self.t is None else math.exp(-(now - self.t) / TRACE_S)
        r = self.c.r
        # How much each output neuron carried the command the circuit just gave. Pursuit: the
        # command is the left-right DNa02 difference d, so left counts +d and right -d (each
        # DNa02 alone barely leaves its resting rate, and its sign flipped from pulse to pulse).
        # Looming: each giant fibre's rate above rest.
        post = np.zeros_like(r)
        if self.pursuit:
            # d as the circuit computes its turn: averaged with the mirrored copy of the brain
            # (one fly's two halves are unequal; see PursuitCircuit). The mirrored copy saw the
            # target on the other side, so its neurons carry the command with the opposite sign.
            m = self.c.r_mirror
            d = 0.5 * ((r[self.out[0]] - r[self.out[1]]) - (m[self.out[0]] - m[self.out[1]]))
            post[self.out] = d, -d
            pushed = np.outer(post, r) - np.outer(post, m)
        else:
            post[self.out] = r[self.out] - self.rest[self.out]
            pushed = np.outer(post, r)
        # x the presynaptic rate x the synapse's sign: positive where the synapse pushed the
        # command the way it went
        credit = pushed * np.sign(self.W0) * self.mask
        self.E = keep * self.E + (1 - keep) * credit
        self.t = now

    def dopamine(self, da, now=None):
        now = time.monotonic() if now is None else now
        used = np.abs(self.E[self.E != 0])
        if used.size == 0:
            return
        e = self.E / (np.abs(self.E) + np.median(used)) * math.exp(-(now - self.t) / TRACE_S)
        gain = np.divide(self.c._W, self.W0, out=np.ones_like(self.W0), where=self.W0 != 0)
        self.c._W[:] = self.W0 * np.clip(gain * (1 + ETA * da * e), GAIN_MIN, GAIN_MAX)

    def change(self):
        """Mean strength of the synapses that have changed, relative to the connectome (1 = none)."""
        gain = np.divide(self.c._W, self.W0, out=np.ones_like(self.W0), where=self.W0 != 0)
        moved = gain[np.abs(gain - 1) > 1e-6]
        return float(moved.mean()) if moved.size else 1.0


plastic: dict[int, Plastic] = {}  # id(circuit) -> its plasticity; only connectome circuits learn


def learning(circuit):
    """Give a connectome circuit plastic synapses (once, when it is built) and return it."""
    plastic[id(circuit)] = Plastic(circuit)
    return circuit


def learn(circuit, now=None):
    """Note the circuit's activity for the eligibility trace (no-op for rules and baselines)."""
    if id(circuit) in plastic:
        plastic[id(circuit)].trace(now)


def interest(brain):
    """How strongly the pursuit circuit now turns toward a target 20 deg to the side, relative
    to the untrained connectome: read from the circuit, not stored. 1 for rules and baselines."""
    pl = plastic.get(id(brain))
    if pl is None:
        return 1.0
    now, base = pl.c._W.copy(), 0.0
    pl.c._W[:] = pl.W0
    base = pl.c.steady_turn(math.radians(20), t=0.13)
    pl.c._W[:] = now
    return pl.c.steady_turn(math.radians(20), t=0.13) / base if base else 1.0


def make_brain(name, seed):
    if name == "rule":
        return None
    from flybrain_models.pursuit import ProportionalSteer, PursuitCircuit

    return (
        ProportionalSteer()
        if name == "baseline"
        else learning(PursuitCircuit.from_pack("pursuit", name, seed))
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
    learn(brain)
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
        learn(brain)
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
        else learning(EscapeCircuit.from_pack("escape", name, seed))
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


def approach_fires(m, rng, n=20):
    """Walking approaches as on the robot: 0.8 s bursts (box grows), 1.5 s still, 10 frames/s,
    3 px of box jitter, the same low-pass as on the robot. Sorted widths at which ``m`` fired."""
    hits = []
    for _ in range(n):
        m.reset()
        w, sm, fired = 0.05, 0.05, None
        while w < 0.26 and fired is None:
            for k in range(23):
                w += 0.004  # one unbroken walk
                sm += 0.1 / (LOOM_SMOOTH_S + 0.1) * (w + rng.gauss(0, 3 / 320) - sm)
                out = m.step(*loom_inputs(sm, 0), 0.1 / args.loom_speedup)
                if out.trigger and fired is None:
                    fired = w
        hits += [] if fired is None else [fired]
    return sorted(hits)


def simulate_strike():
    print(f"\n{'strike':<11} fires in / at width (share of picture; grabs happened at 0.17)")
    for name in [*FLY, "baseline"]:
        for seed in [0] if name in ("connectome", "baseline") else [0, 1]:
            hits = approach_fires(make_loom(name, seed), random.Random(3))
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


def simulate_learning():
    """Dopamine on the circuits' synapses, with a made-up clock: the dog looks at a target 20 deg
    to the left once a second while the object grows in the picture, and a pulse follows 1 s later."""
    print(
        f"\n{'learning':<11} pursuit: turn toward a 20 deg target, x the start | looming: fires in / at width"
    )

    def fires_at(m):
        hits = approach_fires(m, random.Random(3))
        return f"{len(hits):>2}/20 at {hits[len(hits) // 2]:.3f}" if hits else " 0/20"

    plastic.clear()  # the simulations above left circuits with traces on the real clock
    for name in FLY:
        brain, loom, clock = make_brain(name, args.seed), make_loom(name, args.seed), 0.0
        row = [f"start x{interest(brain):.2f} | {fires_at(loom)}"]
        for label, da, n in (("3 rewards", 1, 3), ("6 punishes", -1, 6), ("6 more", -1, 6)):
            for _ in range(n):
                loom.reset()
                for k in range(40):  # 4 s of pursuing while the object grows
                    clock += 0.1
                    loom.step(*loom_inputs(0.08 + 0.002 * k, 0), 0.1 / args.loom_speedup)
                    learn(loom, clock)
                    if k % 10 == 0:  # one look, as turn_step does it
                        brain.reset()
                        brain.step(math.radians(20), args.aim_s)
                        learn(brain, clock)
                clock += 1.0
                for pl in plastic.values():
                    pl.dopamine(da, clock)
            row.append(f"{label} x{interest(brain):.2f} | {fires_at(loom)}")
        plastic.clear()
        print(f"{name:<11} " + "   ".join(row))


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


TARGET = "#b4c06a"  # the yellow-green cylinder, hue ~68
# Measured standing with the arm at 0 (low); they depend on how the camera is taped to the arm.
CLAW_X, X_TOL = args.claw_x, 30  # image column the object should be centred on
GRAB_Y = args.grab_y  # object's lower edge at or below this row = within reach
ARM_FWD = 60  # joint 1: 0 hangs down in front of the chest, 60 points forward
FILL = 150  # target this wide (of 320) = between the open jaws (seen 113 then 270 px, 15:40)
HELD_Y = 225  # after closing, arm down: held target reaches the picture bottom (seen 239)
CLAW_OPEN, CLAW_SHUT = 60, -5  # shortcut: claw sign checked by camera only, not by grip force
AVOID_LANE, AVOID_Y, AVOID_W = 45, 70, 60  # orange this near the claw line = stop and go round
# (lane was 70 until 16:51: orange at the picture edge, x about 35, undid every turn to the target)
STAND_S = 2.0  # from a crawl to fully standing; nothing is sent in this time
MAX_MOVES = 40  # shortcut: hard cap instead of edge detection; the dog is on a table

a = build_parser().parse_args(
    ["--watch", "--rotate", str(args.rotate), "--target-color", TARGET, "--avoid-color", args.avoid]
)
view.PAGE = b"""<!doctype html><meta charset=utf-8><title>arm fetch</title>
<body style="margin:0;background:#111;color:#ddd;font:15px system-ui;text-align:center">
<p><b style="color:#7fbf3f">Box</b>: the target. <b style="color:#4af">Blue box</b>: where it
must be to grab it. Top lines: what the dog is doing now.</p>
<p><button onclick="fetch('/reward',{method:'POST'})" style="font:18px system-ui;padding:8px 18px;
background:#2a6;color:#fff;border:0;border-radius:6px">Good: dopamine (r)</button>
<button onclick="fetch('/punish',{method:'POST'})" style="font:18px system-ui;padding:8px 18px;
background:#b33;color:#fff;border:0;border-radius:6px">Bad: punish (p)</button></p>
<p><button onclick="fetch('/stop',{method:'POST'})" style="font:bold 22px system-ui;padding:12px 60px;
background:#e00;color:#fff;border:0;border-radius:6px">STOP (s, space or Esc)</button></p>
<img src="/stream" style="width:min(96vw,900px)">
<script>onkeydown=e=>{if(e.repeat)return;const k={r:'reward',p:'punish',s:'stop',' ':'stop',Escape:'stop'}[e.key];
if(k){e.preventDefault();fetch('/'+k,{method:'POST'})}}</script></body>"""

state = {"phase": "starting", "doing": "", "moves": 0, "seen": None, "box": None, "loom": None}
fly = {"loom_drive": 0.0, "loom_t": -1e9, "heading": 0.0, "target_heading": None, "events": []}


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
    state["avoid"] = out.get("avoid_box")
    return out.get("overlay"), out.get("box")


def danger():
    """The orange box if orange is close and in the dog's lane, else None. Hard rule, not a
    circuit: it must hold whatever the fly circuits want.
    shortcut: lane and row are guesses (no orange object was measured), tune on a recorded run."""
    ab = state.get("avoid")
    if ab is None or ab[2] < CLAW_X - AVOID_LANE or ab[0] > CLAW_X + AVOID_LANE:
        return None
    return ab if ab[3] >= AVOID_Y or ab[2] - ab[0] >= AVOID_W else None


def dopamine(good):
    """A dopamine pulse from the page's buttons: reward (+1) or punishment (-1). All it does is
    reach the circuits' synapses (Plastic.dopamine); nothing else is stored."""
    for pl in plastic.values():
        pl.dopamine(1 if good else -1)
    fly["width"] = None  # changed looming synapses must not look like a loom: start afresh
    change = "  ".join(
        f"{type(pl.c).__name__} synapses x{pl.change():.2f}" for pl in plastic.values()
    )
    fly["events"].append(
        {"t": time.strftime("%H:%M:%S"), "good": good, "phase": state["phase"], "synapses": change}
    )
    say(
        "dopamine" if good else "punished",
        change or "no connectome circuit is running: nothing learns",
    )


def viewer(reader, preview, loom):
    try:
        watch(reader, preview, loom)
    finally:  # run of 15:30: the viewer died, the box froze, and the dog lunged blind 8 times
        stop.set()


def watch(reader, preview, loom):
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
                width = (box[2] - box[0]) / img.width
                if fly.get("width") is None:
                    loom.reset()
                    fly["width"] = width
                # 3 px of box jitter, sped up 10x, is a faster loom than a hand: without this the
                # circuit fired at 37 px on the robot (2026-12-05 14:55). 0.3 s low-pass.
                fly["width"] += dt / (LOOM_SMOOTH_S + dt) * (width - fly["width"])
                err = (box[0] + box[2]) / 2 - CLAW_X
                out = loom.step(*loom_inputs(fly["width"], err), dt / args.loom_speedup)
                learn(loom)
                fly["loom_drive"] = out.drive / out.threshold if out.threshold else 0.0
                if out.trigger or fly["loom_drive"] >= 1.0:
                    fly["loom_t"] = now
            d = ImageDraw.Draw(img)
            d.rectangle(
                [CLAW_X - X_TOL, GRAB_Y - 6, CLAW_X + X_TOL, GRAB_Y], outline=(68, 170, 255)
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
            w = img.width - 1  # the page shows the picture mirrored; the dog's own maths does not
            preview.push(
                img.transpose(Image.FLIP_LEFT_RIGHT),
                box and (w - box[2], box[1], w - box[0], box[3]),
                [
                    f"NOW: {state['phase'].upper()}  {state['doing']}",
                    f"target: {where}   moves {state['moves']}/{MAX_MOVES}"
                    + ("   ORANGE IN THE WAY" if danger() else ""),
                    "".join(
                        f"{type(pl.c).__name__} synapses x{pl.change():.2f}  "
                        for pl in plastic.values()
                    )
                    + f"loom {fly['loom_drive']:.2f}  heading {fly['heading']:+.0f}"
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
    if args.record:
        os.makedirs(args.record, exist_ok=True)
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
            fly["target_heading"] = wrap_deg(
                fly["heading"] + cam_deg - args.turn_sign * err * DEG_PER_PX
            )

    def stand():
        """Stand up and do nothing else until the dog is up: a command sent while it was still
        rising out of a crawl tipped it over (seen by Mark, 2026-12-05 about 16:55)."""
        # Out of a crawl the front right foot came up cramped and slow (Mark, 16:57): a crawl stops
        # mid-stride with a leg folded under. Sit first (front legs straighten, weight on the
        # rear), then stand. A guess to be checked by eye; --no-sit-first goes straight to kup.
        if args.sit_first:
            cmd("ksit")
            nap(1.2)
        cmd("kup")
        nap(STAND_S)

    def burst(gait, secs):
        state["moves"] += 1
        fly["turning"] = gait.startswith("kvt")
        cmd(gait)
        nap(secs)
        if fly["turning"]:
            cmd("kup")
        else:
            stand()
        cmd(f"i 0 {aim['pan']}")
        # 0.6 was tried at 15:40: reads straight after a turn came out "on line" when the
        # target was 55 px off (runs of 15:52 and 15:59, both missed)
        nap(0.9)  # let the dog and the camera settle before the next look
        fly["turning"] = False

    try:
        say("standing up", "arm low, claw shut")
        fly["turning"] = True  # standing up swings the picture: run of 15:21 fired the loom on it
        cmd("kup")
        cmd("i 1 0")
        cmd(f"i 2 {CLAW_SHUT}")
        nap(2.5)  # camera exposure + stand
        fly["turning"] = False
        lost, last_side, pan = 0, "R", 0

        def fired():  # the looming circuit fired (or is above threshold) in the last 6 s
            return loom is not None and time.monotonic() - fly["loom_t"] < 6.0

        def ready(box):
            wide = box[2] - box[0]
            if loom is None:
                return box[3] >= GRAB_Y and wide >= args.grab_width
            # shortcut: a close, still target never fires the looming circuit, so size alone
            # also starts the grab; drop this if only the circuit may start it
            return fired() or (wide >= args.grab_width and not args.circuit_only)

        def dodge(ab):
            """Back off, turn the orange out of the lane, crawl past while it stays out."""
            # kvtR moves things right in the picture when --turn-sign is -1: push orange outward
            side = "R" if ((ab[0] + ab[2]) / 2 > CLAW_X) == (args.turn_sign < 0) else "L"
            say("avoiding", f"orange at x={(ab[0] + ab[2]) // 2} bottom={ab[3]}: back, turn {side}")
            burst("kbk", 0.6)
            burst(f"kvt{side}", 0.4)
            state["moves"] += 1
            cmd(args.gait)
            t = time.monotonic()
            while not danger() and time.monotonic() - t < 1.5:
                if nap(0.05):
                    break
            stand()

        def steer(err, gait, t_sw, pose=None):
            """The pursuit circuit steers a crawl with the arc gaits: the crawl veers (16:16 a
            target 23 px off line slid past the right jaw; 16:22 took 48 s of stop-and-turn).
            Returns the gait now playing and when it was last switched."""
            want = gait
            if abs(err) > 25:
                left = args.turn_sign * turn_step(brain, err) > 0
                want = args.gait[:-1] + ("L" if left else "R")
            elif abs(err) < 12:
                want = args.gait
            now = time.monotonic()
            if want == gait or now - t_sw < 0.4:
                return gait, t_sw
            cmd(want)
            if pose:
                cmd(pose)  # a new gait puts the arm and claw back
            print(f"         steering the crawl: {want}, target {err:+.0f}px off", flush=True)
            return want, now

        def grab():
            """One motion: keep walking with the arm forward and the claw open until the target
            fills the picture between the jaws, then close. Measured 2026-12-05 15:40: the pose
            holds during kwkF and the cylinder went from 37 to 270 px wide in 0.9 s; Petoi's
            kpick swung to the side and closed short. True when the run is over."""
            why = f"looming circuit [{args.strike}] fired" if fired() else "target close"
            say("grabbing", f"{why}: walking in, claw open, until it fills the picture")
            state["moves"] += 1
            fly["turning"] = True  # the dog's own lunge is not a loom
            cmd(args.gait)
            nap(0.15)
            cmd(f"i 1 {ARM_FWD} 2 {CLAW_OPEN}")
            t, gait, t_sw = time.monotonic(), args.gait, 0.0
            # shortcut: --walk-s cap instead of edge detection; the dog is on a table
            while not stop.is_set() and time.monotonic() - t < args.walk_s:
                b = state["box"]
                if danger() or (b is not None and b[2] - b[0] >= FILL):
                    break
                if time.monotonic() - t > 0.6 and b is not None and b[2] - b[0] < 90:
                    # not yet between the jaws: keep it on the claw line
                    err = (b[0] + b[2]) / 2 - CLAW_X
                    gait, t_sw = steer(err, gait, t_sw, f"i 1 {ARM_FWD} 2 {CLAW_OPEN}")
                nap(0.05)
            cmd(f"i 2 {CLAW_SHUT}")
            nap(0.5)
            stand()  # arm back down; kup also shuts the claw
            cmd(f"i 2 {CLAW_SHUT}")
            nap(0.4)
            if danger():
                fly["turning"] = False
                return False  # the main loop goes round it
            b = state["box"]
            fly["turning"] = False
            fly["loom_t"] = -1e9  # the next try needs a new loom
            if b is None or b[3] < HELD_Y:  # held = green inside the jaws, at the picture bottom
                say("missed", "the claw is empty: backing off to try again")
                burst("kbk", 0.8)
                return False
            run["end"] = "holding the target"
            say("done", "the target is in the claw: sitting down with it")
            cmd("ksit")
            nap(1.5)
            cmd(f"i 2 {CLAW_SHUT}")  # a posture puts the head joints back: keep the grip
            fly["holding"] = True
            nap(4)
            if next_round("holding the target"):
                fly["holding"] = False
                say("round over", "dropping it, backing off")
                cmd(f"i 2 {CLAW_OPEN}")
                nap(1.0)
                stand()
                burst("kbk", 1.2)
                return False
            return True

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
                            "interest_end": round(interest(brain), 2),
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
            ab = danger()
            if ab:
                dodge(ab)
                continue
            box = state["box"]
            if box is None:
                lost += 1
                if lost > 3:
                    side = last_side
                    if fly["target_heading"] is not None:
                        want = wrap_deg(fly["target_heading"] - fly["heading"])  # + = left
                        if abs(want) > 10:  # nearly ahead and still unseen: fall back to side
                            side = "L" if want > 0 else "R"
                        say(
                            f"searching [{args.search}]",
                            f"remembered {want:+.0f} deg: turning {side}",
                        )
                    else:
                        say("searching", f"turning {last_side} to look")
                    # One unbroken turn that ends the moment the target is in view (was 0.6 s
                    # bursts with a 2.7 s look between them). shortcut: 4 s cap, about one turn
                    state["moves"] += 1
                    fly["turning"] = True
                    cmd(f"kvt{side}")
                    t = time.monotonic()
                    while state["box"] is None and time.monotonic() - t < 4.0:
                        if nap(0.05):
                            break
                    cmd("kup")
                    cmd(f"i 0 {aim['pan']}")
                    nap(0.6)
                    fly["turning"] = False
                    lost = 0
                nap(0.2)
                continue
            lost = 0
            cx, bottom = (box[0] + box[2]) / 2, box[3]
            err = cx - CLAW_X  # + = target is to the right of the claw
            wide = box[2] - box[0]
            remember(err)
            keen = interest(brain)
            if keen < 0.3:  # punished until the pursuit circuit no longer turns to the target
                say(
                    "ignoring",
                    f"the pursuit circuit turns to it {keen:.0%} as hard as at the start",
                )
                state["moves"] += 1
                nap(1.5)
                continue
            if ready(box) and abs(err) <= X_TOL:
                # Second look: the 15:52 run read "on line" straight after a turn, started the
                # grab 55 px off, and the cylinder slid past the left jaw.
                nap(0.3)
                b = state["box"]
                if b is None or abs((b[0] + b[2]) / 2 - CLAW_X) > X_TOL:
                    continue
                if grab():
                    break
                continue
            if abs(err) > X_TOL and args.aim == "body":
                last_side = "L" if err * args.turn_sign < 0 else "R"
                want = args.turn_sign * turn_step(brain, err)  # + = kvtL
                # Run of 14:30 on 2026-12-05: sixteen 0.15 s bursts did not turn the dog at all,
                # one 0.30 s burst moved the target 106 px (about 20 deg). So: dead time + rate.
                secs = max(0.24, min(0.8, 0.15 + abs(want) / args.turn_dps))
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
                    nap(0.8)
                continue
            else:
                near = GRAB_Y - bottom < 40
                say(
                    "walking",
                    f"forward: bottom {bottom}/{GRAB_Y}, width {wide}/{args.grab_width}px"
                    + ("" if loom is None else f", loom {fly['loom_drive']:.2f}"),
                )
                if loom is None:
                    burst(args.gait, 0.3 if near else 0.8)
                    continue
                # One walk, no stop-and-look steps: the box grows steadily, which is what the
                # looming circuit detects, and its firing goes straight into the grab.
                state["moves"] += 1
                cmd(args.gait)
                t, done, gait, t_sw = time.monotonic(), None, args.gait, 0.0
                # shortcut: --walk-s cap per walk instead of edge detection; the dog is on a table
                while not stop.is_set() and time.monotonic() - t < args.walk_s:
                    b = state["box"]
                    if danger() or b is None or abs((b[0] + b[2]) / 2 - CLAW_X) > 90:
                        break  # orange, lost, or too far off for an arc: stop and turn on the spot
                    if ready(b):
                        done = grab()
                        break
                    gait, t_sw = steer((b[0] + b[2]) / 2 - CLAW_X, gait, t_sw)
                    nap(0.05)
                if done:
                    break
                if done is None:
                    stand()
    finally:
        stop.set()
        if not run.pop("logged", False):
            run.update(
                moves=state["moves"],
                seconds=round(time.monotonic() - t0, 1),
                dopamine=fly["events"],
                interest_end=round(interest(brain), 2),
            )
            with open(RUNS, "a") as f:
                f.write(json.dumps(run) + "\n")
        if fly.get("holding") and not fly.get("stopped"):
            say("sitting", "holding the target; Stop or the next run resets the pose")
            bot.close(rest=False)  # stays sitting with the claw shut
        else:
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
        simulate_learning()
    else:
        main()
