"""Aim and snap: the pursuit circuit turns the head (and the arm on it) toward a target, the
looming-escape circuit closes the claw when the target grows fast in the picture.

Input per camera frame: the target's bearing from the image centre (rad, + = left, None when
not seen) and its width as a share of the picture (0..1). ASSUMED, not measured on the robot:
the width-to-proximity map (W_FAR, W_NEAR) and the aim tolerance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from flybrain_models.escape import EscapeCircuit, ProximityThreshold
from flybrain_models.pursuit import ProportionalSteer, PursuitCircuit

W_FAR, W_NEAR = 0.10, 0.60  # box width (share of picture) mapped to looming proximity 0 and 1
AIM_TOL = math.radians(10)  # the claw closes only when the target is this close to centre
HALF_FOV = math.radians(30)
PAN_LIMIT = 80.0  # deg, as flybrain_edge.bittle.protocol.DEFAULT_PAN_LIMIT_DEG
CLAW_OPEN, CLAW_CLOSED, HOLD_S = 60, 0, 1.5  # deg, joint 2: as scripts/arm-fetch (checked by camera)
BRAINS = ("connectome", "rewired", "random", "baseline")


@dataclass
class SnapOutput:
    pan_deg: float  # head pan target
    turn: float  # rad/s from the aim brain
    drive: float  # looming drive relative to its threshold (1 = fires)
    strike: bool  # close the claw now
    claw_deg: int


def width_to_proximity(width: float | None) -> float:
    if width is None:
        return 0.0
    return min(1.0, max(0.0, (width - W_FAR) / (W_NEAR - W_FAR)))


class SnapController:
    def __init__(self, aim: str = "connectome", strike: str = "connectome", seed: int = 0):
        self.aim = ProportionalSteer() if aim == "baseline" else PursuitCircuit.from_pack("pursuit", aim, seed)
        self.loom = ProximityThreshold() if strike == "baseline" else EscapeCircuit.from_pack("escape", strike, seed)
        self.reset()

    def reset(self) -> None:
        self.aim.reset()
        self.loom.reset()
        self.pan = 0.0
        self._hold = 0.0

    def step(self, bearing: float | None, width: float | None, dt: float) -> SnapOutput:
        turn = self.aim.step(bearing, dt).turn
        self.pan = max(-PAN_LIMIT, min(PAN_LIMIT, self.pan + math.degrees(turn) * dt))
        prox = width_to_proximity(width if bearing is not None else None)
        b = bearing or 0.0  # a target to one side reaches that side's looming neurons more
        left = prox * (1.0 if b >= 0 else max(0.0, 1 + b / HALF_FOV))
        right = prox * (1.0 if b <= 0 else max(0.0, 1 - b / HALF_FOV))
        out = self.loom.step(left, right, dt)
        strike = bool(out.trigger) and bearing is not None and abs(bearing) < AIM_TOL
        self._hold = HOLD_S if strike else max(0.0, self._hold - dt)
        claw = CLAW_CLOSED if self._hold > 0 else CLAW_OPEN
        return SnapOutput(self.pan, turn, float(out.drive / out.threshold) if out.threshold else 0.0, strike, claw)
