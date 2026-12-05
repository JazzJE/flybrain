"""Simulated score for aim-and-snap: uv run python -m fly_snap.benchmark

A target of 6 cm starts 60 cm away at a random bearing. "approach": it comes to 6 cm (should be
grabbed while centred). "hover": it stays far and drifts sideways. "pass": it sweeps across far
away. Camera ASSUMED as in the kit's pursuit benchmark: 15 Hz, 2 deg noise, +-30 deg view.
"""

from __future__ import annotations

import json
import math
import random
import sys

from fly_snap.core import AIM_TOL, BRAINS, HALF_FOV, SnapController

DT, SIZE, REACH = 1 / 15, 0.06, 0.12


def episode(ctl: SnapController, kind: str, rng: random.Random) -> dict:
    ctl.reset()
    az = math.radians(rng.uniform(-25, 25))  # world bearing of the target
    d, v = 0.6, rng.uniform(0.15, 0.6)
    drift = math.radians(rng.uniform(-20, 20)) if kind != "approach" else 0.0
    if kind == "pass":
        az, drift = math.radians(-28 * rng.choice((-1, 1))), 0.0
        drift = -math.copysign(math.radians(40), az)
    strikes, t = [], 0.0
    while t < 4.0:
        if kind == "approach":
            d = max(0.06, d - v * DT)
        az += drift * DT
        rel = az - math.radians(ctl.pan)
        seen = abs(rel) < HALF_FOV
        width = min(1.0, SIZE / (2 * d * math.tan(HALF_FOV)))
        o = ctl.step(rel + math.radians(rng.gauss(0, 2)) if seen else None, width if seen else None, DT)
        if o.strike:
            strikes.append((abs(rel), d))
        t += DT
    good = [s for s in strikes if s[1] <= REACH and s[0] < AIM_TOL]
    return {"kind": kind, "grab": bool(good), "strikes": len(strikes),
            "aim_err": math.degrees(good[0][0]) if good else None,
            "final_err": math.degrees(abs(az - math.radians(ctl.pan)))}


def score(aim: str, strike: str, seeds=(0,), n: int = 60) -> dict:
    rows = []
    for seed in seeds:
        ctl = SnapController(aim, strike, seed)
        rng = random.Random(1000)  # the same episodes for every model
        rows += [episode(ctl, k, rng) for k in ("approach", "hover", "pass") for _ in range(n)]
    ap = [r for r in rows if r["kind"] == "approach"]
    other = [r for r in rows if r["kind"] != "approach"]
    errs = [r["aim_err"] for r in ap if r["aim_err"] is not None]
    return {"aim": aim, "strike": strike,
            "grabbed": sum(r["grab"] for r in ap) / len(ap),
            "false_strikes_per_episode": sum(r["strikes"] for r in other) / len(other),
            "aim_err_at_grab_deg": sum(errs) / len(errs) if errs else None,
            "final_aim_err_deg": sum(r["final_err"] for r in ap) / len(ap)}


def main() -> int:
    rows = [score("connectome", "connectome"), score("rewired", "connectome", (0, 1, 2)),
            score("random", "connectome", (0, 1, 2)), score("connectome", "rewired", (0, 1, 2)),
            score("connectome", "random", (0, 1, 2)), score("baseline", "baseline")]
    print(f"{'aim brain':<12}{'strike brain':<14}{'grabbed':>8}{'false/ep':>10}{'aim err':>9}{'final err':>11}")
    for r in rows:
        e = "-" if r["aim_err_at_grab_deg"] is None else f"{r['aim_err_at_grab_deg']:.1f}"
        print(f"{r['aim']:<12}{r['strike']:<14}{r['grabbed']:>8.0%}{r['false_strikes_per_episode']:>10.2f}{e:>9}{r['final_aim_err_deg']:>11.1f}")
    if len(sys.argv) > 1:
        json.dump(rows, open(sys.argv[1], "w"), indent=1)
    assert set(BRAINS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
