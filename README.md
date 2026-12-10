# Testudog

A four-legged robot dog, its MuJoCo model, and the reinforcement-learning code that
teaches it to walk, now including rough terrain using the Unitree L2 lidar.

## What's where

| Folder | What it is |
|---|---|
| `testudog/` | The Python package: robot model (`robot*.xml`, `assets/`), control law, motor model, and training code. Imported as `testudog`. Do not move files inside it; the code finds the XMLs by fixed paths. |
| `testudog/rl/mjlab/` | Training in MuJoCo through mjlab. **This is what runs on the cluster.** `env_cfg.py` = flat walking, `env_cfg_rough.py` = rough terrain with the height map (Stage 1), `train.py` = launcher, `render_video.py` = videos, `evaluate.py` = success rate per terrain, with and without the height map (both take `--task dog` for the dog warm-start policy). |
| `testudog/retarget/` | Dog mocap to Unitree Go1: 10 keypoints, trunk/leg scale ratios, whole-body IK, mjlab motion `.npz` (`retarget_dog.py` = CLI). |
| `testudog/rl/mjlab/tracking_go1.py` | Go1 tasks on that motion: `Testudog-Go1-DogTracking` (stage 1) and `Testudog-Go1-DogWarmStart-Velocity` (stage 2, started from stage 1 via `warm_start.py`). |
| `testudog/rl/mjlab/tracking_testudog.py` | The same on Testudog: `Testudog-DogTracking`, then `Testudog-DogWarmStart-Rough` (rough-terrain velocity following with the height map, warm-started from tracking; `cluster/warmstart_testudog_rough.sbatch`). |
| `testudog/rl/mjlab/tracking_testudog.py` (continued) | `Testudog-DogReady` (trained: `runs/testudog_dog_ready_2026-11-04/model_11997.pt`, results in `docs/onboard_program_plan.md`): the noisy-map policy with 0-40 ms motor delay, a torque penalty and standing still (`cluster/finetune_testudog_dog_ready.sbatch`). |
| `testudog/rl/policy_contract.py` | What the policy sees: the 56 body values and the 29 x 17 height-map grid. |
| `testudog/onboard/` | The program that runs the dog noisy-map policy on the robot (`docs/onboard_program_plan.md`). Robot side is numpy only; `sim_robot.py` stands in for the hardware. `python -m testudog.onboard.check_phase0` proves it matches training. |
| `testudog/nav/` | Navigation layer (design Stage 5), numpy only: elevation grid -> traversability cost (`costmap.py`: steps over 11 cm and slopes over 25 degrees blocked, grown by the robot's 0.28 m clearance) -> A* path (`planner.py`) -> forward speed and yaw rate for the frozen walking policy (`follower.py`), tied together in `controller.NavController`. |
| `testudog/lab/` | The same tasks for Isaac Lab (`env_cfg_rough.py` is Stage 1). Written, not yet run. |
| `testudog/isaac/` | Isaac Sim robot and L1 lidar models. |
| `docs/` | `perceptive_policy.html`: the design (inputs, network, training stages). `media/`: height-map pictures and walking videos. |
| `cluster/` | SLURM job scripts for the UMIACS Nexus cluster (partition `tron`, account `nexus`). |
| `runs/` | Training outputs copied to this Mac: checkpoints (`model_<iteration>.pt`) and their settings. `mac_smoke_tests/` holds the short CPU test runs. |
| `archive/` | Older prototypes (`Testudog-rl-jits-model`, `mj`, `mujoco_testing`). Kept for reference, not used. |
| `.venv-mjlab/` | Python environment for mjlab on this Mac (mjlab 1.5.3, mujoco 3.10, torch 2.14.1). |

## Common commands

Run from this folder.

Short training test on the Mac's CPU (8 robots, 3 iterations):

```bash
.venv-mjlab/bin/python -m testudog.rl.mjlab.train Testudog-Velocity-Rough-Teacher --env.scene.num-envs 8 --agent.max-iterations 3 --gpu-ids None
```

Video of a checkpoint walking, beside its height map (terrain `type:row`, rows 0-9 easy to hard):

```bash
.venv-mjlab/bin/python -m testudog.rl.mjlab.render_video runs/rough_teacher_2026-10-20/model_700.pt --clips stairs_up:2 obstacles:3 --out docs/media/walk.mp4
```

Success rate of a checkpoint per terrain type and row, with the height map and with it
blanked to a level floor. A success means the robot is still up after 10 s at 0.4 m/s and has
moved 2.5 m (half a tile). This small version takes about 3 minutes on the Mac's CPU; for
real numbers, run the full sweep on the cluster (`cluster/eval_rough_teacher.sbatch`, 50
robots per tile):

```bash
.venv-mjlab/bin/python -m testudog.rl.mjlab.evaluate runs/rough_teacher_ft2/model_17998.pt --rows 0 5 9 --terrains flat stairs_up obstacles --episodes 3
```

Dog motion on the Go1 (clips from google-research/motion_imitation `retarget_motion/data/*_joint_pos.txt`, saved to `data/dog_mocap/`):

```bash
.venv-mjlab/bin/python -m testudog.retarget.retarget_dog data/dog_mocap/dog_trot_joint_pos.txt --loop 24 --out data/motions/go1_dog_trot.npz --video docs/media/go1_dog_trot.mp4
.venv-mjlab/bin/python -m testudog.rl.mjlab.train Testudog-Go1-DogTracking --env.commands.motion.motion-file data/motions/go1_dog_trot.npz
.venv-mjlab/bin/python -m testudog.rl.mjlab.warm_start <tracking model.pt> logs/rsl_rl/go1_dog_warm_start_velocity/warmstart/model_0.pt
.venv-mjlab/bin/python -m testudog.rl.mjlab.train Testudog-Go1-DogWarmStart-Velocity --agent.resume True --agent.load-run warmstart --agent.load-checkpoint model_0.pt --env.commands.motion.motion-file data/motions/go1_dog_trot.npz
.venv-mjlab/bin/python -m testudog.rl.mjlab.render_dog_video runs/go1_dog_warm_start_velocity_2026-10-30/model_4999.pt --motion data/motions/go1_dog_trot.npz --out docs/media/go1_dog_velocity.mp4
```

## On the cluster (UMIACS Nexus)

| Path | What |
|---|---|
| `~/testudog/testudog/` | Copy of the package. Edits here on the Mac must be copied over again (rsync). |
| `~/testudog/jobs/` | Copy of `cluster/`. Submit with `sbatch ~/testudog/jobs/train_rough_teacher.sbatch`. |
| `/fs/nexus-scratch/sadaki/venvs/mjlab/` | Python environment (same versions as the Mac). |
| `/fs/nexus-scratch/sadaki/testudog_runs/` | Training outputs: checkpoints every 100 iterations, TensorBoard logs, SLURM logs. |

Evaluate a checkpoint: `sbatch ~/testudog/jobs/eval_rough_teacher.sbatch <path/to/model_N.pt>`.
Results go to `/fs/nexus-scratch/sadaki/testudog_runs/eval/`.

Check jobs with `squeue -u sadaki` (on the cluster, not the Mac).

## Status

- Stage 1 (privileged teacher on rough terrain): run 2 training on the cluster, job 7939449, warm-started from run 1's `model_1700.pt` with heading commands, speed-gated gait rewards and a 0.05-1.0 noise range. Expected to finish around 2026-10-22 06:30, at iteration 12,001. Outputs in `testudog_rough_teacher_v2/`.
  - Run 1 (job 7933278, started 2026-10-20 19:11) was cancelled at iteration ~1,700: it walked on flat ground but stalled at stairs. Its checkpoints are kept in `testudog_rough_teacher/2026-10-20_19-11-06/`.
  - Fine-tune (run 3) prepared, not submitted: task `Testudog-Velocity-Rough-Teacher-FT`, job script `cluster/finetune_rough_teacher.sbatch`. Adds a step-aware foot lift (swing target rises by the step ahead, up to +10 cm) and scattered boxes in place of the box grid, which had a trench the robot would not cross. Starts from run 2's final checkpoint.
- Stage 2 (student with a noisy height map, the version that can run on the robot): trained (job 8069221, 3,000 iterations, teacher fine-tune 4 `model_23996`); student `testudog_student/2026-10-29_20-44-08/model_2999.pt`, copy on this Mac in `runs/testudog_student/`. `rl/mjlab/env_cfg_student.py` (student and teacher inputs, L2 map-noise model in `mdp.noisy_height_scan`), `rl/mjlab/distill.py` (DAgger with rsl_rl's Distillation; GRU student), `cluster/distill_student.sbatch`. Evaluated against the teacher with `cluster/eval_student_vs_teacher.sbatch` (job 8073037, results in `runs/eval/*_8073037.json`): 90 % success overall with full L2 map noise vs the teacher's 92 % with an exact map; same 90 % with a clean map; 77 % with the map blanked. Weakest: stairs up 10.3 cm (78 % vs 97 %) and fast descents of 12.8-14 cm stairs (34 % falls at 0.8 m/s).
  - Continued to 6,000 iterations at full map noise (job 8095715): `testudog_student/2026-11-01_01-07-10/model_5998.pt`. Eval job 8106466 (`runs/eval/*_8106466.json`): 91 % with full noise (teacher 92 %), 92 % clean map, 79 % blanked. Stairs up 10.3 cm 78 % -> 88 %; stairs down 12.8 cm at 0.5 m/s 94 % -> 84 %. Copy loss levelled off (0.20 -> 0.19), so more distillation alone gives little.
  - Stage 2b, student PPO fine-tune (job 8107032, 3,000 iterations, ~3 h, started 2026-11-01 15:15): task `Testudog-Velocity-Rough-Student-PPO` (fine-tune 4's stairs-heavy mix, student input at full map noise). Warm start `testudog_student_ppo/warmstart/model_0.pt` from `rl/mjlab/student_to_ppo.py`: model_5998 as the GRU actor, the teacher's critic. Job script `cluster/finetune_rough_teacher.sbatch` with `TASK=Testudog-Velocity-Rough-Student-PPO,WARMSTART=model_0.pt`. Result `testudog_student_ppo/2026-11-01_15-16-28/model_2999.pt` (copy in `runs/testudog_student_ppo/`), eval job 8112667 (`runs/eval/*_8112667.json`): 92 % with full map noise (= teacher), 93 % clean map, 83 % blanked. Stairs down 14 cm 78 % -> 91 %; at 0.8 m/s falls on stairs 12-47 % -> 0-12 %. Still fails stairs up of 12.8 cm and more (16 %, 0 %). Exploration noise grew 0.10 -> 0.48 during training (the eval uses the mean action).
  - Stage 2c, stairs fine-tune (job 8147025, 3,000 iterations from Stage 2b's model_2999, ~3 h, started 2026-11-03 15:13): task `Testudog-Velocity-Rough-Student-Stairs` (since removed; its settings were replaced by the climb tasks below). Diagnosis behind it: 12.8 cm steps up succeed 0 / 16 / 53 % at 0.3 / 0.5 / 0.8 m/s, so the robot climbs on momentum; swing height does not grow before taller steps, and neither motor torque nor leg reach is the limit. Fixes: the swing-arc reward stays on while a step >= 4 cm is ahead (it was gated off when stalled), 40 % of commands on stair tiles are slow and straight (0.15-0.5 m/s, `rl/mjlab/commands.py`), and raw actions past +-1 are penalised (the knees ran bang-bang at ~+-5). The clip moved from rsl_rl into the action term; exploration noise capped at 0.3. **Result: worse, do not use.** `testudog_student_stairs/2026-11-03_15-13-58/model_5998.pt` (copy in `runs/testudog_student_stairs/`), eval job 8150891 (`runs/eval/*_8150891.json`): 90 % overall, but stairs up 10.3 cm 100 % -> 22 % and 12.8 cm at 0.8 m/s 53 % -> 3 %. It stops at the first riser (~1.1 m) and steps in place: lifting the gate brought back run 1's trotting in place, and swing height did not grow. Knee at the clip 95 % -> 81 %. The best student is still Stage 2b's `model_2999`.
  - Stage 2d, climb reward (2026-11-04, 3,000 iterations each from Stage 2b's model_2999, ~3 h): `env_cfg_student.testudog_student_climb_env_cfg`. Adds `mdp.climb_progress`, which pays only for new height the stance feet reach (stepping in place earns nothing), keeps the action clip in the env and the penalty on raw actions past it, and drops Stage 2c's ungated swing reward. Two runs: `Testudog-Velocity-Rough-Student-Climb` (job 8167286) and `...-Climb-Slow` (job 8167288, adds 40 % slow straight commands on stair tiles). Outputs `testudog_student_climb{,_slow}/2026-11-04_20-19-00/model_5998.pt` (copies in `runs/`), eval jobs 8180112 / 8180115 (`runs/eval/`). **Result: small gain, not a fix.** Overall 93 % / 93 % with full map noise (model_2999: 92 %). Stairs up 12.8 cm at 0.5 m/s 16 % -> 38 % / 34 %; 14 cm still 0-3 %; at 0.3 m/s 12.8 cm still 0-3 %, so slow commands in training did not teach a slow climb. Costs: slow stairs down 12.8-14 cm 50 % -> 3-16 % (stalls, few falls; distance 2.4-2.5 m -> 1.7-2.1 m. At 0.3 m/s a success needs 2.5 of the 3.0 m commanded, so 0.3 m/s success rates exaggerate small slowdowns), stairs down 14 cm at 0.5 m/s 91 % -> 78 % with 22 % falls (Climb), more falls at 0.8 m/s. 32 robots per tile, so differences under ~15 points are noise. The best all-round student is still Stage 2b's `model_2999`.
- Stairs-up probes (2026-11-08): is 12.8-14 cm a motor limit? The teacher never passed 12.8 cm steps up at 0.5 m/s more than 38 % of the time (fine-tune 3; fine-tune 4: 16 %), and during climbs the knee and thigh sit at the 1.5 Nm motor cap. Two 1,000-iteration runs from `model_23996` on 10-15 cm stairs up only (`env_cfg_rough.testudog_rough_teacher_probe_env_cfg`): `Testudog-Velocity-Rough-Teacher-Probe` (real motors, job 8281279) and `...-Probe-Strong` (1.5x torque, job 8281281). Each is evaluated with `cluster/eval_stairs_compare.sbatch` (`TASK=ft2_strong` for the strong one) beside `model_23996` on the same motors. `evaluate.py` now also reports `rise_m`, the highest the base got above its start (on stairs, rise / step height = steps climbed). If only the strong run learns, the motors are the limit and a teacher retrain will not fix it. **Result: not a motor limit.** 1,000 iterations (28 min) on tall stairs alone taught the real-motor teacher to climb: at 0.5 m/s, 12.8 cm 19 % -> 72 % and 14 cm 0 % -> 44 %; at 0.8 m/s 38 % -> 94 % and 16 % -> 72 %, with falls 41 % -> 6 % on 12.8 cm. The 1.5x-torque run did no better (53 %, 38 % at 0.5 m/s), and 1.5x torque alone does not help `model_23996` (19 % -> 6 %). So fine-tune 4 failed for lack of training time on tall steps, not torque, and the knee at its limit is not what blocks it. Cost of stairs-only training: stairs down got worse (14 cm at 0.5 m/s 88 % -> 72 %, falls 12 % -> 25 %). Checkpoints `runs/testudog_rough_teacher_probe{,_strong}/model_24995.pt`, results `runs/eval/stairs_*_8281676.json` (real motors) and `*_8281678.json` (1.5x).
- Turning and navigation (2026-11-08): `rl/mjlab/eval_turning.py` tests spinning in place, walking an arc and a 90 degree corner on every terrain (evaluate.py only walks straight). `rl/mjlab/nav_course.py` runs the planner in `testudog/nav/` on top of the Stage 2b student over pillar fields, mixed-height blocks and rolling hills (`--mode straight` drives straight at the goal for comparison). Hill tiles need `sim.nconmax` 256: at the teacher's 96 MuJoCo Warp crashed on the CPU. Course results (6 robots per tile, 30 s, `runs/eval/nav_*_student_ppo_2999.json`): planner 83 % reached, 12 % fell; straight at the goal 53 % reached, 40 % fell. Pillars and mixed blocks: planner 83-100 % per tile vs 17-67 % straight. Hills rows 0-1 (typical slope 7-15 deg) 83-100 % both ways; rows 2-3 (22-28 deg) 0 % both ways, 67-83 % fell: the cost map passes them (under 25 deg averaged over 0.6 m), but the walking policy falls on curved hills of that steepness, which it never trained on. Paths walked are 1.5-1.8x the straight distance vs 1.0-1.3x for the shortest path (turning overshoot, see eval_turning). Turning (8 robots per tile, rows 3/6/9, `runs/eval/turning_*.json`): almost no falls (0 % except a few on the hardest stairs and obstacles), but loose yaw tracking, the same for the teacher (model_23996) and the student: turning in place ends 83-111 % of the commanded angle on average (62-65 % of robots within +-25 %), and a 90 degree corner 28-183 % (10-11 % within +-25 %): with a yaw-rate command of 0 after the turn, heading drifts. The planner closes the loop on heading, so this costs path length rather than goals.
- Teacher fine-tune 5 (run 7): task `Testudog-Velocity-Rough-Teacher-FT5` (`env_cfg_rough.testudog_rough_teacher_ft5_env_cfg`), from the stairs-up probe's `model_24995` (loads unchanged; same actions and observations as fine-tune 4). Fine-tune 4's mix plus wave hills (10 % of tiles, `sim.nconmax` 256), yaw tracking weight 1 -> 2, and stairs-up rows at 6-15 cm (were 3-14 cm). An earlier version from model_23996 with the climb reward and an in-env action clip and penalty was submitted (smoke 8282217) and replaced before its full run started: the probes showed neither is needed. Full run 8282292 finished as `model_27994` (reward 86; hills curriculum level 3.3 -> 2.2). Evaluated beside `model_23996`, both in the FT5 task (jobs 8319119-8319129, `runs/eval/model_2{3996,7994}_v*_8319*.json`, `turning_model_*_83191*.json`). **Result: no gain, do not distill from it.** Overall with the map 87 % -> 85 % at 0.5 m/s, 87 % -> 87 % at 0.8 m/s. Hills 37 % -> 40 % / 35 % -> 41 %, still with 22-98 % falls from row 1 up. Stairs up got worse: 64 % -> 48 % at 0.5 m/s (rows 4-6 94/88/52 % -> 56/30/4 %), so the probe's climbing was lost in the mixed curriculum. Turning unchanged despite the doubled yaw weight (spin 60 % -> 60 %, arc 28 % -> 30 %, corner 10 % -> 9 % within +-25 %). The best student is still Stage 2b's `model_2999`.
- Real L2 height map on the robot (driver, odometry, elevation mapping): not started.
