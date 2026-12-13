# L2 lidar height map pipeline

The robot's replacement for the training ray-caster: it gives the dog policy the same 29 x 17 height scan
(`onboard/contract.py`, inputs 72-564) from the Unitree L2, with a timestamp the control loop checks.
This is Phase 4 in `onboard_program_plan.md`. Code: `testudog/perception/`.

## What it has to produce

| | Training (`env_cfg_rough.terrain_scan`, `mdp.height_scan`) | Robot (`perception.sampler`) |
|---|---|---|
| Grid | 29 x 17 at 5 cm, x -0.5..0.9, y -0.4..0.4, x fastest | `sampler.CELLS`, same order (tested against mjlab's `GridPatternCfg`) |
| Frame | base x, y and heading; level in roll and pitch | `frames.heading` of Point-LIO's base pose |
| Value | `base_z - terrain_z - 0.35`, clipped to +-1 | `contract.scan_from_heights`, base and map in the same odometry frame, so height drift cancels |
| Per cell | one ray straight down from base height | the map cell the point falls in (nearest, no blending across a step edge) |
| Above the base | not seen (rays start at base height) | points above the base are dropped |
| No ground found | the clip (+1, a pit) | the nearest known cell behind it in its row; the clip only if the whole row is unknown |
| Errors | `L2_MAP_NOISE` + 100-300 ms delay | measured below; Phase 4 measures them on the robot |

## Processes

```
L2 ──UDP──> unilidar_sdk2 ROS 2 driver ──/unilidar/cloud, /unilidar/imu──> Point-LIO (L2 config)
                                                                              │ registered cloud (world, ~10 Hz)
                                                                              │ IMU pose (world, 100+ Hz)
                                                                              v
                                           perception.ros_node: ElevationMap.integrate per cloud
                                                                 sample() at 50 Hz, newest pose
                                                                              │ UDP 127.0.0.1:27493
                                                                              │ 493 float32 + lidar time + coverage
                                                                              v
                                           control loop: perception.link.UdpMapSource (an onboard MapSource)
                                           map older than 500 ms in WALK -> DAMP (onboard.controller)
```

The control loop never waits on perception: `UdpMapSource.latest()` drains the socket without blocking and returns
the newest scan with its age (now minus the time of the newest lidar cloud in the map, both `time.monotonic()`).
Until the first scan arrives the age is infinite, so walking on the map faults at once. For Phase 3 the loop keeps
`FixedFlatMap`; switching to the lidar is swapping one object.

## Stages

**1. L2 driver.** `unilidar_sdk2`, ROS 2 package `unitree_lidar_ros2`. Default topics `unilidar/cloud` and
`unilidar/imu`, frames `unilidar_lidar` and `unilidar_imu`. The IMU axes are parallel to the lidar's, offset
(-0.0077, -0.0147, 0.0067) m (`frames.L2_IMU_IN_LIDAR`). Before Phase 4: confirm the L2 cloud axes are the frame
the `lidar` body in `robot_mjlab.xml` was built for (the L1 SDK frame), or every map will be turned.

**2. Point-LIO.** Unitree's `point_lio_unilidar` has an L2 launch (`mapping_unilidar_l2.launch`) but is ROS 1
(Noetic). On ROS 2 use a port (several exist, e.g. `point_lio_ros2`) with Unitree's L2 config copied in, and check:
the lidar-to-IMU extrinsic matches the SDK offset, gravity alignment is on (the map needs world z up), and the
topic names, which differ between ports (`ros_node` takes them as parameters). It runs on the CPU.

**3. Elevation map.** `perception.elevation_map`, numpy, CPU. A 4 m square of 5 cm cells around the robot, in
the odometry frame, shifted in whole cells as the robot walks. Per cloud, each cell takes its dominant surface
(the densest 4 cm band of heights) and fuses it with the old height by variance. A reading far from the old one
replaces it only if it has at least half as many points behind it, so points spilled off a riser or seen past an
occluding corner do not move step edges. Points on the body (a box in the base frame) and above the base are
dropped; small holes are filled from neighbours; the ground under the body is seeded at start-up, where the L2
cannot see. About 2-3 ms per cloud on this machine.

`elevation_mapping_cupy` (ROS 2 Jazzy, release 2.2.0) is the alternative the design doc assumed. It needs an
NVIDIA GPU, so it only fits if the onboard computer is a Jetson, and its output would still go through
`sampler` (read its `elevation` layer into an `ElevationMap`-shaped grid). Start with the CPU map: it is
testable on the Mac, the policy only needs a 1.4 x 0.8 m patch, and it already matches training on the synthetic
terrain below.

**4. Scan.** `perception.sampler.sample`, under 1 ms. **5. Link.** `perception.link`, one 2 KB datagram per scan.

## Synthetic check

`python -m testudog.perception.check_synthetic --out docs/perception_synthetic.json` runs the map and sampler
against a simulated L2 (64,000 rays/s over its hemisphere from the real mount pose, 2 cm range noise, exact
odometry) while the base walks at 0.4 m/s with trot-like roll, pitch and yaw wobble. Every policy step the scan
is compared with the exact ray-cast scan at the same pose. For scale, training's own noise model (misregistration,
cell noise, spikes; no drift or missing patches) is scored the same way at the same poses.

| Terrain | Median error | 95th pct | Cells within 4 cm | Cells off > 10 cm | Training model: within 4 cm / off > 10 cm |
|---|---|---|---|---|---|
| flat | 0.1 cm | 0.4 cm | 100 % | 0 % | 94.7 % / 0.5 % |
| 10 cm step | 0.1 cm | 0.5 cm | 99.5 % | 0 % | 94.2 % / 0.8 % |
| 15 degree ramp | 0.2 cm | 0.7 cm | 100 % | 0 % | 94.4 % / 0.5 % |
| 12.8 cm stairs | 0.2 cm | 9.4 cm | 87.4 % | 2.6 % | 91.4 % / 3.7 % |

On flat ground, a step and a ramp the map is better than what the policy was trained on. Stairs are the weak
case: from its belly the L2 cannot see tread tops higher than itself, so on 12.8 cm stairs up to 17 % of the
cells (the far end of the scan) are never seen and hold the last tread seen instead. The tread edges just in
front of risers are the other source. This omits odometry error and the legs, which the real test will add.

Tests: `python -m pytest tests` (numpy only, under 5 s).

## Open items, in order

1. **Confirm the L2 cloud axes** against the `lidar` body frame (above).
2. **Onboard computer.** Decides CPU map or `elevation_mapping_cupy`, and whether ROS 2 Jazzy or Humble.
3. **Point-LIO on ROS 2** with the L2 config; record a bag of the robot standing and carried over a step.
4. **Legs in the scan.** The body box drops the body but not the legs; feet and shins under the base will show up
   as raised ground. Add spheres around the knee and foot positions from the joint encoders (forward kinematics
   from `robot_mjlab.xml`), passed into `integrate`.
5. **Phase 4 measurement.** Carry and then walk the robot over a measured step and ramp, log the scans, and compare
   noise, missing cells, drift and delay with `L2_MAP_NOISE` and `MAP_DELAY_MS` (100-300 ms). Retrain if outside.
6. **Tall stairs.** Check what the training ray-caster returns for terrain above the base (a ray starting inside a
   stair), so cells the L2 cannot see read the same in both.

`ros_node.py` is written but has not run: there is no ROS 2 here and no robot yet.
