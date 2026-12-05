"""From the target's direction and size to a gait.

The fly's pursuit circuit (``flybrain_models.pursuit``, the same one that turns the head in
fly-pursuit) turns the direction into a turn command; the turn command and the target's width
pick one of the robot's gaits. The baselines from the same package can stand in for the circuit.
"""

from __future__ import annotations

from .vision import Sighting

BRAINS = (
    "connectome",
    "single-brain",
    "no-aotu019",
    "rewired",
    "random",
    "proportional",
    "bang-bang",
)


def make_brain(name: str):
    from flybrain_models.pursuit import BangBangSteer, ProportionalSteer, PursuitCircuit

    return {
        "connectome": PursuitCircuit.from_pack,
        "single-brain": lambda: PursuitCircuit.from_pack(mirror_average=False),
        "no-aotu019": lambda: PursuitCircuit.from_pack(ablate=("AOTU019",)),
        "rewired": lambda: PursuitCircuit.from_pack(variant="rewired"),
        "random": lambda: PursuitCircuit.from_pack(variant="random"),
        "proportional": ProportionalSteer,
        "bang-bang": BangBangSteer,
    }[name]()


class Smoother:
    """Walking sways the camera left and right with every step (on the robot the target's
    direction flipped side every 0.6 s while walking). Average over about ``seconds``."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.value: Sighting | None = None

    def reset(self) -> None:
        self.value = None

    def add(self, s: Sighting, dt: float) -> Sighting:
        if self.value is None or self.seconds <= 0:
            self.value = Sighting(s.bearing_deg, s.width_frac, s.pixels, s.height_frac)
        else:
            k = min(1.0, dt / self.seconds)
            v = self.value
            self.value = Sighting(
                v.bearing_deg + k * (s.bearing_deg - v.bearing_deg),
                v.width_frac + k * (s.width_frac - v.width_frac),
                s.pixels,
                v.height_frac + k * (s.height_frac - v.height_frac),
            )
        return self.value


def choose_gait(turn_deg_s: float | None, width: float | None, current: str, a) -> str:
    """``current`` is the gait running now; ``a`` holds the thresholds (see cli.py)."""
    if turn_deg_s is None or width is None:
        return "up"
    # hysteresis on distance: stop when close, start again only when clearly further away
    if width >= a.stop_width or (current == "up" and width >= a.go_width):
        return "up"
    if abs(turn_deg_s) >= a.spin_turn:
        return "vtL" if turn_deg_s > 0 else "vtR"
    if abs(turn_deg_s) >= a.curve_turn:
        return "wkL" if turn_deg_s > 0 else "wkR"
    if width >= a.slow_width:
        return "crF"  # close: crawl forward, slower and gentler than walking
    return "wkF"


def search_gait(last_bearing_deg: float) -> str:
    """Target just left the picture: turn in place toward the side where it was last seen."""
    return "vtL" if last_bearing_deg > 0 else "vtR"


MIRROR = {"vtL": "vtR", "vtR": "vtL", "wkL": "wkR", "wkR": "wkL"}


class Legs:
    """Sends a gait only when it changes and the last one has run ``min_gait_s`` (about one
    step cycle); stopping is always sent at once. ``turn_sign=-1`` swaps left and right."""

    def __init__(self, bot, min_gait_s: float, turn_sign: int = 1, on_send=None):
        self.bot, self.min_gait_s, self.turn_sign = bot, min_gait_s, turn_sign
        self.on_send = on_send
        self.current = "up"  # as chosen (before any left/right swap)
        self.since = -1e9
        self.sent = 0

    def want(self, gait: str, now: float, force: bool = False) -> None:
        if gait == self.current:
            return
        if gait != "up" and not force and now - self.since < self.min_gait_s:
            return
        skill = MIRROR.get(gait, gait) if self.turn_sign < 0 else gait
        if self.bot is not None:
            self.bot.skill(skill, wait=False)
        if self.on_send is not None:
            self.on_send(skill)
        self.current, self.since = gait, now
        self.sent += 1
