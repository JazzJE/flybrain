# Fly snap (aim and snap)

Two fly circuits, one camera, one claw, on a Petoi Bittle X + Arm. The pursuit circuit (LC10a ->
AOTU019 / AOTU025 -> DNa02, 265 neurons) turns the head and the arm on it toward a target. The
looming-escape circuit (LPLC2, LC4 -> giant fibre, 351 neurons) closes the claw when the target
grows fast in the picture and the turn is near zero.

```bash
uv sync
uv run python -m fly_snap.benchmark                 # simulated score: real, shuffled, random wiring, baseline
uv run fly-snap --mock --remote --open              # button remote on the simulated dog
uv run fly-snap --port /dev/cu.usbmodemXXXX --remote --open   # the real dog: it stands, buttons move claw and arm
uv run fly-snap --port /dev/cu.usbmodemXXXX --claw-test       # open and close the claw twice
```

## State (2026-12-05)

- `core.py`: `SnapController.step(bearing, width, dt)` gives the head pan, the strike and the claw angle.
  The width-to-proximity map and the aim tolerance are assumed, not measured.
- `benchmark.py`, simulated, 60 approaches per model: real wiring grabs 95 %, shuffled aim wiring 29 %,
  random aim 1 %, shuffled strike wiring 98 %, random strike 0 %, proportional turn + width threshold
  100 %. No model struck at a non-target: those cases are too easy and must be made harder.
- `cli.py`: still the hello-robot loop plus `--claw-test` and `--remote`. **Not done:** the loop that
  reads a camera and runs `SnapController` on the robot.

## The claw on the real dog (learned the hard way)

- Joint 2. With calibration offset 0: 60 = open, 0 = shut (direction taken from
  `scripts/arm-fetch/fetch.py`, checked there by camera; an earlier version of this demo had it reversed).
  **Never command more than 60**: with a shifted zero an 80 deg command made the claw snap and click (the owner checked afterwards: the gear did not skip, the claw is fine). The code clamps to `CLAW_MAX_DEG`.
- Do not change the claw's calibration offset (`c 2 <n>`) to open it wider:
  it moves the whole range into the mechanical stop. Re-seat the gear on the servo shaft instead
  (Petoi's Joint Calibrator page), with the servo held at zero.
- Petoi's automatic claw calibration `c-2` froze the board on firmware B10_250622.
- The voice module is on by default and starts skills by itself in a noisy room.
- Opening the USB port resets the board: wait for `Ready!` before sending anything.

## What was done

- 2026-12-05: corrected the note: the claw gear did not skip.
- 2026-12-05: claw direction corrected to 60 = open, 0 = shut, as in scripts/arm-fetch.
- 2026-12-05: demo created: controller, simulated benchmark, claw test, button remote; claw limits after the claw snapped and clicked on the robot (no gear damage).
