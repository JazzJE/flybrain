# Dog follow

A Bittle X follows a green color target and turns away from an orange avoid-color patch. The
camera in its mouth finds the largest matching color regions, and the fly's pursuit circuit from
[fly-pursuit](../fly-pursuit/README.md) (LC10a -> AOTU019 / AOTU025 -> DNa02, 265 neurons from
the FlyWire connectome) turns where the target is into a turn. Where fly-pursuit turns only the
head toward a face, here the legs walk: the turn and the target's size pick a gait. You drive
the target dog with its own controller.

## What you need

- the follower: a Bittle X, over Bluetooth (or USB);
- its Grove Vision AI V2 camera in the mouth, plugged into the laptop by **its own USB-C
  cable** (the laptop needs the camera's images; the robot's camera socket only passes the face
  model's boxes). Leave enough cable for the dog to walk;
- the target: a green object at the follower's height;
- the avoid cue: a clearly orange object or marker in the camera view.

## Run it

```bash
uv sync
uv run dog-follow --mock --open                     # green target and offset orange marker
uv run dog-follow --mock --benchmark 90             # every brain on the simulator, with scores
uv run dog-follow --watch --open                    # real camera, no robot: check what it sees
uv run dog-follow --watch --open --target-color '#b6bf00' --avoid-color '#cf8659'
uv run flybrain-bittle ble-run -- uv run dog-follow --ble Bittle05 --i-have-space --open
uv run dog-follow --port COMx --i-have-space --pickup --open  # one-time claw pickup on an Arm model
```

The default target color is green (`#b6bf00`); the default avoid color is orange (`#cf8659`).
Color matching uses a hue window (`--color-hue-tolerance`, default 14 degrees) and minimum
saturation/value thresholds. The live view highlights the selected green patch in green and
the orange avoid region in orange. Seeing orange makes the dog turn away until orange has been
absent for `--lost-s` seconds. The dog stops in front of the green target when its bounding-box
height exceeds 70% of the image height (`--stop-height`, default `0.70`). This is color matching,
not object recognition:
other objects with those colors can also trigger it. Custom hex colors are also drawn by the
simulator, so the same settings can be explored with `--mock`.

With `--pickup` on a Bittle X+Arm, the follower waits until the green target reaches the usual
70%-height stop threshold and is within 10 degrees of the image centre. It opens the claw, waits
1 second, walks forward for `--pickup-step-s` (0.4 seconds by default), sends the stand skill,
then closes the claw. This runs once per launch. The robot's firmware must identify as
`Bittle X+Arm`, and real movement still requires `--i-have-space`.

If the robot does not answer the OpenCat identification query at startup, dog-follow exits before
sending gait commands. Confirm the robot's COM port and power, and close any other serial app.

The live view (http://127.0.0.1:8770/, `--http-port`) shows the camera image enlarged, with the
selected target in **green**, the orange avoid cue in **orange**, and a white line straight ahead.
The text overlay shows the target bearing and width or the avoidance turn, plus the gait. In
Flydeck the card is "Dog follow".

`--camera-port /dev/cu.usbmodem...` gives the camera's port (`ls /dev/cu.*`); without it the
CH343 ports are probed as in fly-pursuit. `--debug-dir DIR` saves an annotated frame twice a
second, `--save-raw` also the camera's own JPEGs.

### `dog run`, `dog stop`

`dog` starts it in the background and stops it so the robot lies down:

```bash
echo 'alias dog="$HOME/flybrain/demos/dog-follow/dog"' >> ~/.zshrc
echo 'export DOG_ROBOT=Bittle05' >> ~/.zshrc        # your follower's Bluetooth name
source ~/.zshrc
dog run          # finds the camera port by itself; dog run --watch: camera only
dog log          # what it prints
dog stop         # Ctrl-C to the program: the robot rests
```

## What happens 10 times a second

1. **See.** The camera sends a 240 x 240 JPEG of every frame (`AT+SAMPLE=-1`). It is turned
   upright (`--rotate`, 90 on our robot: the camera sits sideways in the mouth). Separate hue
   masks find the configured green target and orange avoid cue; nearby patches are joined. The
   largest patch of each color gives its **direction** (+ = left), width and height as fractions
   of the image. The robot stands when the green target is taller than 70% of the image.
2. **Smooth.** Walking sways the camera with every step, so direction and width are averaged
   over about 0.6 s (`--smooth-s`).
3. **Steer.** The direction goes into the pursuit circuit (`--brain`, default the
   mirror-averaged connectome), which returns a turn command in deg/s.
4. **Pick a gait.**

   | Condition | Gait |
   |---|---|
   | target at least 85 % of the picture wide (`--stop-width`), until it drops below 60 % | stand (`up`) |
   | turn above 95 deg/s (target about 19 degrees off centre) | turn in place (`vtL`, `vtR`) |
   | turn above 40 deg/s (about 8 degrees) | walk in a curve (`wkL`, `wkR`) |
   | target at least 55 % wide | crawl (`crF`) |
   | otherwise | walk (`wkF`) |
   | target lost for 0.5 s | turn toward where it was last seen for 4 s (`--search-s`), then stand |

   A gait runs at least 1.2 s (`--min-gait-s`, about one step cycle) before another is sent;
   stopping is sent at once. `--turn-sign -1` swaps left and right gaits.

## Measured on the robot, and not

One Bittle X (Bluetooth name Bittle05) with the camera on USB, and a second robot dog with a
yellow Post-it on its back as the target, 2026-12-01:

- Images: 345 in 31 s and 779 in 63 s (about 11-12 a second), with `AT+SAMPLE`.
- The image is turned 90 degrees on this robot (`--rotate 90`); with it, a target on the left
  read +22 degrees and on the right -14 degrees.
- The camera's colours are pale: a yellow object close to the lens had a saturation of 70-90
  (of 255), hence `--sat-min 55`. Light cardboard falls in the same range.
- A 102 s walking run with the first settings (no smoothing, curve above 12 deg/s, turn in
  place above 70, 0.6 s per gait): good for the first 15 s while the target was close. Then,
  with the target 18-20 % wide, its direction flipped left-right every 0.6 s (body sway); the
  program asked for a new gait about 4 times a second, walked straight 5-10 % of the time and
  turned in place about 45 %, which looked like shuffling backwards. Replaying that run's
  target positions through the current settings: 35 gait commands a minute instead of 89,
  walking straight 55 % of the time, no turning in place. That replay is open-loop (the robot
  would have moved differently); **the current settings have not yet been run on the robot.**
- Not measured: gait speeds, the camera's real field of view, the stop distance at 0.85 (meant
  as touching the Post-it), and following a target driven by its controller for more than a
  minute.

## Simulator scores

`uv run dog-follow --mock --benchmark 90` runs every brain on three target paths of 90
simulated seconds each. The target (10 cm wide) drives 6 cm/s on a winding path and waits 4 s
every 20 s; the follower moves by its gait. **Assumed, not measured**: the gait speeds (walk
12 cm/s, crawl 5, curve 10 cm/s at 25 deg/s, turn in place 45 deg/s) and the sway (+-7 degrees
at 1.7 Hz). The whole pipeline runs unchanged on the drawn JPEGs.

| Brain | Target in view | Mean off-centre | Mean distance | Near (in view, 8-40 cm) |
|---|---|---|---|---|
| Connectome (mirror-averaged) | 76 % | 11.5° | 12.9 cm | 76 % |
| Connectome, single brain | 46 % | 16.1° | 15.7 cm | 43 % |
| Without AOTU019 | 33 % | 15.0° | 16.1 cm | 33 % |
| Rewired (same cell types, shuffled) | 35 % | 14.4° | 16.5 cm | 34 % |
| Random network | 34 % | 16.3° | 135.1 cm | 3 % |
| Proportional (baseline) | 73 % | 11.5° | 14.7 cm | 73 % |
| Bang-bang (baseline) | 80 % | 10.9° | 13.3 cm | 80 % |

What it shows: the fly's wiring matters (shuffled, random, single-brain and AOTU019-less
circuits lose the target two to three times as often), and the connectome steers about as
well as the two tuned baselines, not better (between them). This matches fly-pursuit's own
benchmark. Three paths per brain is a small sample.

## Files

| File | What it is |
|---|---|
| `src/dog_follow/cli.py` | flags, the loop, the benchmark |
| `src/dog_follow/camera.py` | the camera on USB: JPEG frames (SSCMA, reusing fly-pursuit's parser) |
| `src/dog_follow/vision.py` | yellow threshold, biggest patch, direction and width |
| `src/dog_follow/steer.py` | brains, smoothing, gait choice, the gait sender |
| `src/dog_follow/sim.py` | the simulator: target, follower, drawn camera frames, scores |
| `src/dog_follow/view.py` | the live view |
| `src/dog_follow/flydeck.py` | the Flydeck card |
| `dog` | `dog run` / `dog stop` |
| `tests/test_dog_follow.py` | simulator tests: `uv run pytest demos/dog-follow` |
