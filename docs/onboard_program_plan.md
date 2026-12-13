# Onboard program for Testudog: plan

Runs `runs/testudog_dog_noisy_map_2026-11-03/2026-11-03_15-37-20.onnx` on the robot.
Phase 0 is built and passes (`testudog/onboard/`, status below); nothing has run on hardware. Measurements: `docs/onboard_probe.json`, from `docs/onboard_probe.py`
(3 tiles: flat, random_rough row 5, stairs_up row 5; 8 robots each, 10 s, 0.4 m/s, full map noise).

## Input contract: 565 floats, in this order

| Slots | Term | Size | Joint order | Source on the robot |
|---|---|---|---|---|
| 0-11 | clip joint angles, absolute | 12 | **model** | ONNX output `joint_pos` at the clip frame |
| 12-23 | clip joint velocities | 12 | **model** | ONNX output `joint_vel` at the clip frame |
| 24-29 | roll/pitch error to the clip | 6 | - | IMU tilt + clip base quaternion (`body_quat_w[0]`) |
| 30-32 | base angular velocity, body frame | 3 | - | gyro through `imu_mount.py` |
| 33-44 | joint angle minus home | 12 | `JOINT_ORDER` | encoders |
| 45-56 | joint velocity | 12 | `JOINT_ORDER` | encoders |
| 57-68 | last raw policy output, unclipped | 12 | `JOINT_ORDER` | own memory |
| 69-71 | vx, vy, yaw rate command | 3 | - | joystick |
| 72-564 | `base_z - terrain_z - 0.35`, clipped to +-1 | 493 | - | elevation map, 29 x 17, x fastest, cell 0 at (-0.5, -0.4), yaw-aligned |

Model order: frontright, backleft, backright, frontleft. `JOINT_ORDER`: frontleft, frontright,
backright, backleft. Each leg is hip, leg, knee.

Block 24-29: `delta = yaw_of(q_robot * inv(q_clip))`, `rel = inv(q_robot) * delta * q_clip`, then the first
two columns of `rel`'s rotation matrix, row by row. Yaw cancels, so a tilt-only attitude is enough
(measured difference 5e-7).

Action: `target = home + raw * [0.25, 0.5, 0.8 per hip, leg, knee]`, in `JOINT_ORDER`, no clip.
Motors: kp 60, kd 0.5, target held for the 20 ms policy period, no bias feed-forward.
Clip frame: advance by 1 every step and wrap at 984 in the program; the ONNX clamps at 983.

All 565 values and the action match the simulator to 1.1e-6 (Phase 0 trace replay, 8 terrains, 5 clip wraps).

## Do not reuse

- `rl/control.py` `action_to_joint_targets`: 0.25 scale and a +-1 clip, the old velocity policy's contract.
- ONNX metadata `joint_stiffness` / `joint_damping`: these are the motors' resistance, not gains.
- ONNX metadata `joint_names`: model order, but the action output is `JOINT_ORDER`.
- `policy_contract.actor_observation_size()`: the 56-value velocity layout.

## Measured

| Condition | Falls of 24 | Note |
|---|---|---|
| Baseline | 0 | |
| Action 20 ms late | 0 | |
| Action 40 ms late | 8 | 4 on rough, 3 on stairs, 1 on flat |
| Body-sensor noise on | 0 | |
| Body noise + 20 ms | 0 | |
| Start at rest from home, clip frame 25 | 0 | |
| Zero command | 0 | keeps trotting, drifts 0.2-0.45 m in 10 s |

Motor load (baseline; PD formula sampled at 50 Hz, clamped at 9 N m):

| | Hip | Leg | Knee | Rating |
|---|---|---|---|---|
| RMS torque, N m | 3.6 | 3.3 | 4.7 | 3.0 continuous |
| Time at the 9 N m clamp | 1.6 % | 1.5 % | 15 % | |
| Peak speed, rad/s | 10.5 | 19.6 | 26.2 | 33.5 no-load at 24 V |

Zero command still costs 4.5 N m RMS on the knees. Simulation has no motor heating model.

## Program

Three parts, so a slow map can never delay the motors:

- **Control loop**, 50 Hz policy, 200 Hz motor I/O, plain Python + numpy at first. The network is 455k
  multiply-adds (0.17 ms per step at p99 on the Mac, whole controller). Weights come from a `.npz` made
  once from the ONNX, so the robot needs no onnxruntime. Move to C++ only if measured jitter requires it.
- **Perception**, separate process: L2 -> Point-LIO -> elevation map -> 29 x 17 sample with timestamp.
  ROS 2 stays on this side, because those packages live there.
- **Operator**: joystick, plus a hardware e-stop that does not depend on any software.

States: `DAMP -> STAND_UP -> STAND -> WALK`, stop back to `STAND`, then `STAND_DOWN -> DAMP`. Nothing moves
until the IMU has read about 1 g. Stop slows the command at 0.8 per second, settles 0.5 s, then ramps to home.
Any fault goes to `DAMP` and latches: tilt past 45 deg, no IMU samples, motor replies over 50 ms old,
non-finite value, motor over 80 C, map older than 500 ms.
A target clamp to the joint limits is the only change to the policy's output.

CAN estimate: 12 motors, command + reply, 1 Mbit/s: 62 % load at 200 Hz on one bus, 31 % on two. Use two.
Latency budget: under 20 ms from sensor read to motor command.

## Phases

| Phase | Needs | Passes when |
|---|---|---|
| 0. Software in the loop | Mac only | Observation builder matches a recorded sim trace to 1e-5; the program walks plain MuJoCo through a fake motor layer |
| 1. Bench, no policy | robot on a stand | Every joint's sign and zero match within 0.01 rad; IMU axes correct; latency measured |
| 2. Legs in the air | stand, policy on | Loop jitter and latency in budget; faults reach `DAMP` |
| 3. Flat walking, gantry | fixed flat map, no lidar | 30 s walks, motor temperatures logged |
| 4. Perception | L2 pipeline | Map error and delay on a measured step and ramp fit the noise model (else retrain with the real values) |
| 5. Real map | Phases 3 + 4 | Single step, then ramp, then stairs |

Phase 3 needs no lidar: the policy with a blanked map scored 100 % on flat ground and on rough ground, so a
fixed flat map keeps hardware walking independent of the perception work.

## Phase 0 status: passed (policy `dog_ready_11997`)

```bash
.venv-mjlab/bin/python -m testudog.onboard.check_phase0 --out docs/phase0_results.json
```

- Trace replay: worst input and action error 7.7e-7. Deliberately swapped joint orders fail it.
- Seven injected faults all go limp and refuse to stand until cleared.
- Crouch, stand, walk 27 s (0.4, 0.8, turning, zero), stop, lie down on plain MuJoCo with the real IMU path:
  passes clean, with sensor noise, at 8 ms latency, and at 16 ms + noise. 0.38-0.42 m/s at a 0.4 command, tilt
  filter error 0.6-1.3 deg RMS. Results: `docs/phase0_results.json` (old policy: `docs/phase0_results_8998.json`).
- Stopping mid-trot: 20/20 upright from 0.4 and 0.8 m/s. Without the slow-down, the old policy gave 17/20 at 0.8 m/s.
- Zero command on the stand frame: 0.017 m drift in 10 s, then three walk and stand cycles without a fault.

Not covered: flat floor only, one seed per condition, ideal motors (no friction error, no CAN), the fixed flat
map rather than a real one, and no real-time loop or CAN driver yet. Those arrive with Phases 1-2.

## Hardware-readiness fine-tune: done

Task `Testudog-DogReady`, job 8167353 (`cluster/finetune_testudog_dog_ready.sbatch`), 3,000 iterations from
`model_8998`, 2 h 50 min. Result `testudog_dog_ready/2026-11-04_20-19-00/model_11997.pt`, copy in
`runs/testudog_dog_ready_2026-11-04/`; onboard bundle `data/onboard/dog_ready_11997.npz`. It adds 0-40 ms motor delay,
a torque penalty (sum of tau^2, which is what heats a motor), and zero command meaning stand still.

The full delay dropped reward to 0.16 at the first iteration; episodes were back over 900 steps within 50 iterations.

Success with the delay on, 0.4 m/s, full map noise (jobs 8180113 and 8180114, `docs/model_*_v0.4_n1_*.json`, 50 robots
per cell):

| | old `model_8998` | new `model_11997` |
| --- | --- | --- |
| all terrain | 87 % | 96 % |
| flat, rough, slope up | 93-95 % | 100 % |
| slope down | 64 % | 89 % |
| stairs up, mean | 72 % | 81 % |
| stairs up, row 8 | 54 % | 46 % |
| stairs up, row 9 | 46 % | 16 % |

The hardest stairs got worse. The likely cause is the torque penalty, but that was not isolated from the other two
changes. If those stairs matter, the next run is a lower `READY_TORQUE_WEIGHT`.

Load, from `docs/dog_ready_probe.py` (24 robots on flat, rough, stairs row 5; delay and full map noise on; applied
torque; results in `docs/dog_ready_probe_*.json`):

| walking | old 0.4 m/s | new 0.4 m/s | old 0.8 m/s | new 0.8 m/s |
| --- | --- | --- | --- | --- |
| falls of 24 | 2 | 0 | 5 | 0 |
| RMS hip, leg, knee (N m) | 3.2, 5.1, 6.6 | 1.7, 4.1, 5.5 | 3.1, 5.6, 6.9 | 1.9, 5.2, 6.3 |
| knee at the 9 N m limit | 33 % | 22 % | 38 % | 32 % |

These torques are higher than the plan's first estimate (knee 4.7) because that one had no delay and computed torque
from the action. On Phase 0's clean flat map the new knee RMS is 3.7-4.0 N m, against 4.7-5.3 for the old policy.
All of these are above the 3 N m continuous rating, and heat goes with the square: 3.7 is 1.5x the rated heating and 5.5
is 3.4x. Hardware walking stays limited by run time and motor temperature. Standing costs 2.2, 1.4, 2.4 N m.

Standing (zero command, 11 s): 0 of 24 fell, 0.02-0.03 m mean drift, 0.056 m worst. It holds still but not at home.
On plain MuJoCo the back-right leg settled 23 deg off at the thigh and 39 deg at the knee, and the policy commands that
pose. All four feet stayed on the ground, 27-36 N each. One run, so it may differ from run to run. The stop ramp
still returns to true home. A later fine-tune could add a reward for the home pose while standing.

Video: `docs/media/testudog_target_vs_actual.mp4` (`testudog/rl/mjlab/render_target_vs_actual.py`). Mean joint error to
the clip is 14 deg RMS on flat ground, 15 on rough, 17 on stairs, higher for a moment when starting or stopping.
Stand and walk cycles (0, 0.4, 0, 0.4, 0, 0.8, 0): 23 of 24 finished, one fall on stairs. The controller now moves every
command at 0.8 units per second (`TWIST_RATE`), up as well as down. Repeated with 96 robots
(`docs/dog_ready_probe_rate.json`): 1 fall with instant commands, on stairs at 0.4 m/s, and 0 with the limit. That
difference is too small to show the limit helps, so transitions on stairs stay a small risk of about 1 in 100. The limit
stays because it costs nothing measurable and stops the operator stepping the command.

The clip table has one extra frame, the home pose, after its 984 frames. `PolicyBundle` keeps it out of the loop
(`stand_frame`), and `ObservationBuilder.set_standing` selects it at exactly zero command and resumes at frame 25,
the same rule as `StandingMotionCommand`. Without this, `start_frame` would have become 984.

## Phase 1 tools: built, not run on hardware

- `onboard/ak60.py`: the AK60-6 MIT frames from the CubeMars manual (ranges P +-12.5 rad, V +-45 rad/s,
  T +-15 N m, kp 0-500, kd 0-5; reply temperature byte minus 40).
- `onboard/can_robot.py`: `CanRobot`, the `RobotIO` for the robot. SocketCAN through python-can, one
  thread doing motor I/O at 200 Hz on both buses, the controller's `write` only replaces the held command.
  Clamps targets to the MJCF joint limits, goes limp (kp 0, kd 1) on a non-finite command or 100 ms without
  one, reports the stalest motor's reply age, temperatures and driver error codes. A non-zero error code is
  now a controller fault too.
- `onboard/hardware.json`: bus, driver ID, direction and offset per joint. **Placeholders**: front legs
  on can0, back on can1, IDs 1-12 in `JOINT_ORDER`. Edit the IDs to the real wiring first.
- `onboard/check_phase1.py`: limp-motor bench checks, run in this order:

```bash
python -m testudog.onboard.check_phase1 sign --write   # flips wrong directions; run again until it passes
python -m testudog.onboard.check_phase1 zero --write   # offsets from the zero pose; run again without --write
python -m testudog.onboard.check_phase1 imu --imu <module:function>
python -m testudog.onboard.check_phase1 all --imu <module:function> --out docs/phase1_results.json
```

The sign check names the joint that moved, so a swapped ID shows up as "X moved instead". The zero check
flags an error near 60 deg as a rotor-turn slip (a 6:1 gear on one rotor encoder can power up a turn off).
The IMU check expects body axes at the base origin, x forward, y left, z up, and checks three held poses
and the sign of three rotations. Tests: `pytest tests/onboard` (fake motors on a fake bus, 26 tests).

Still open for Phase 1: the IMU driver (`ImuSource`, which IMU is undecided), the real wiring and IDs,
and checking the manual's ranges and temperature offset against this unit's firmware (a wrong velocity
or torque range shows as scaled readings; a wrong temperature offset fails the plausibility check).

## Needed from the hardware side before Phase 1

Onboard computer (the docs assume Jetson Orin class for `elevation_mapping_cupy`), CAN adapter and bus split,
which IMU feeds the policy (the L2's own or a separate one), and the AK60-6 MIT limits from the manual.
