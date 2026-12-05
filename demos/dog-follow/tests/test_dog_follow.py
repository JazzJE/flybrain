"""Smoke tests on the simulator: no robot, no camera."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from dog_follow.cli import build_parser, main
from dog_follow.flydeck import SPEC
from dog_follow.sim import SimWorld
from dog_follow.steer import Legs, choose_gait
from dog_follow.vision import _biggest_blob, find_colors, hex_rgb


def test_spec_is_valid():
    SPEC.validate()
    argv = SPEC.argv("mock", {}, 0)
    assert argv[0] == "--mock" and "--i-have-space" in argv
    assert build_parser().parse_args(argv).rotate == 90


def test_sees_the_drawn_target_on_the_correct_side():
    a = build_parser().parse_args(["--mock"])
    w = SimWorld()
    for ty, sign in ((8.0, 1), (-8.0, -1)):  # target to the follower's left, then right
        w.tx, w.ty = 40.0, ty
        s, _ = find_colors(
            w.render(
                "up",
                a.rotate,
                target_color=hex_rgb(a.target_color),
                avoid_color=hex_rgb(a.avoid_color),
            ),
            a,
        )
        assert s is not None and np.sign(s.bearing_deg) == sign, s
    w.tx, w.ty = 12.0, 0.0
    near, _ = find_colors(
        w.render("up", a.rotate, hex_rgb(a.target_color), hex_rgb(a.avoid_color)), a
    )
    w.tx = 60.0
    far, _ = find_colors(
        w.render("up", a.rotate, hex_rgb(a.target_color), hex_rgb(a.avoid_color)), a
    )
    assert near.width_frac > far.width_frac


def test_mock_green_target_exceeds_stop_height_when_near():
    a = build_parser().parse_args(["--mock"])
    w = SimWorld()
    w.tx, w.ty = 9.0, 0.0
    green, _ = find_colors(
        w.render("up", a.rotate, hex_rgb(a.target_color), hex_rgb(a.avoid_color)), a
    )
    assert green is not None and green.height_frac > a.stop_height


def test_follower_stops_when_green_target_exceeds_height(monkeypatch):
    from dog_follow.cli import Follower
    from dog_follow.vision import Sighting

    class Brain:
        def reset(self):
            pass

        def step(self, bearing, dt):
            return SimpleNamespace(turn=0.0)

    monkeypatch.setattr("dog_follow.cli.make_brain", lambda _: Brain())
    sent = []
    legs = Legs(SimpleNamespace(skill=lambda gait, wait: sent.append(gait)), 1.0)
    legs.want("wkF", 0.0)
    follower = Follower(build_parser().parse_args(["--mock"]), legs)

    gait = follower.step(Sighting(0.0, 0.5, 1000, 0.71), None, 1.0, 0.1)

    assert gait == "up"
    assert sent == ["wkF", "up"]


def test_large_orange_patch_still_turns_away(monkeypatch):
    from dog_follow.cli import Follower
    from dog_follow.vision import Sighting

    monkeypatch.setattr("dog_follow.cli.make_brain", lambda _: None)
    sent = []
    legs = Legs(SimpleNamespace(skill=lambda gait, wait: sent.append(gait)), 1.0)
    follower = Follower(build_parser().parse_args(["--mock"]), legs)

    gait = follower.step(None, Sighting(10.0, 0.9, 1000, 0.9), 1.0, 0.1)

    assert gait == "vtR"
    assert sent == ["vtR"]


def test_biggest_blob_picks_the_largest_region():
    m = np.zeros((20, 20), bool)
    m[2:4, 2:4] = True  # 4 pixels
    m[10:15, 5:12] = True  # 35 pixels
    assert _biggest_blob(m).sum() == 35


def test_gaits_and_hysteresis():
    a = build_parser().parse_args([])
    assert choose_gait(None, None, "wkF", a) == "up"
    assert choose_gait(0.0, 0.9, "wkF", a) == "up"  # close: stop
    assert choose_gait(0.0, 0.7, "up", a) == "up"  # not yet far enough to walk again
    assert choose_gait(0.0, 0.3, "up", a) == "wkF"
    assert choose_gait(60.0, 0.3, "wkF", a) == "wkL"
    assert choose_gait(-200.0, 0.3, "wkF", a) == "vtR"


def test_legs_swap_sides_without_resending():
    sent = []
    legs = Legs(SimpleNamespace(skill=lambda g, wait: sent.append(g)), 1.0, turn_sign=-1)
    legs.want("wkL", 10.0)
    legs.want("wkL", 10.5)
    assert sent == ["wkR"]


def test_runs_on_the_simulator():
    assert main(["--mock", "--http-port", "0", "--duration", "4", "--warmup-s", "0.5"]) == 0


def test_reports_ready_to_flydeck():
    env = dict(os.environ, FLYDECK_STATUS="1")
    out = subprocess.run(
        [sys.executable, "-m", "dog_follow.cli", "--mock", "--http-port", "0", "--duration", "2"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=True,
    ).stdout
    events = [json.loads(ln[8:])["event"] for ln in out.splitlines() if ln.startswith("FLYDECK ")]
    assert events[:2] == ["state", "ready"]
