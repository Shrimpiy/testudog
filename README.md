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
| `testudog/rl/mjlab/tracking_testudog.py` (continued) | `Testudog-DogReady-TallStairs` (not trained yet): DogReady with half the torque penalty and a 10-15 cm stairs-up column beside the full mix, 1,000 iterations from `model_11997` (`cluster/finetune_testudog_dog_tall_stairs.sbatch`). |
| `testudog/rl/policy_contract.py` | What the policy sees: the 56 body values and the 29 x 17 height-map grid. |
| `testudog/onboard/` | The program that runs the dog noisy-map policy on the robot (`docs/onboard_program_plan.md`). Robot side is numpy only; `sim_robot.py` stands in for the hardware. `python -m testudog.onboard.check_phase0` proves it matches training. |
| `testudog/perception/` | The L2 lidar -> height map pipeline for the robot (`docs/perception_pipeline.md`), numpy only apart from `ros_node.py`: elevation map, the 29 x 17 scan sampled from it, and the UDP link to the control loop. `python -m testudog.perception.check_synthetic` runs it against a simulated L2; `python -m pytest tests` tests it. |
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

<p align="center">
  <img src="docs/media/presentation/1_stairs_noisy_lidar.gif" width="49%" alt="Best student climbing stairs with a noisy height map">
  <img src="docs/media/presentation/2_nav_around_wall.gif" width="49%" alt="The robot navigating around a wall">
</p>
<p align="center"><sub>Left: the best student (Stage 2b, <code>model_2999</code>) on stairs with a noisy height map. Right: navigating around a wall.</sub></p>

### At a glance

| | Stage | State | Best result |
|---|---|---|---|
| ✅ | **1. Teacher** (exact height map, rough terrain) | Trained; fine-tunes 1-5 done | `model_23996` (fine-tune 4): 92 % success |
| ✅ | **2. Student** (noisy height map, runs on the robot) | Trained | **Stage 2b `model_2999`: 92 % with full map noise, same as the teacher** |
| ⚠️ | Stairs **up** of 12.8 cm and more | Still the weak spot | Not a motor limit (see the probes); needs more training on tall steps |
| ✅ | **Navigation** (A* planner on the student) | Works in simulation | 83 % of goals reached vs 53 % walking straight at them |
| ⬜ | **Real L2 height map on the robot** (driver, odometry, elevation mapping) | Not started | |

> **Use this checkpoint:** `testudog_student_ppo/2026-11-01_15-16-28/model_2999.pt` (copy in `runs/testudog_student_ppo/`). Every later student and teacher run was compared against it, and none did better all round.

---

### Stage 1: privileged teacher on rough terrain

<p align="center">
  <img src="docs/media/readme/teacher_stairs.gif" width="70%" alt="Teacher climbing stairs, with its height map">
</p>
<p align="center"><sub>Teacher <code>model_20997</code> climbing stairs (row 7, 0.5 m/s); right panel: the height map it sees.</sub></p>

| Run | Job | What changed | Outcome |
|---|---|---|---|
| Run 1 | 7933278 | First run (started 2026-10-20 19:11) | Cancelled at ~1,700 iterations: walked on flat ground, stalled at stairs. Kept in `testudog_rough_teacher/2026-10-20_19-11-06/` |
| Run 2 | 7939449 | Warm start from run 1's `model_1700.pt`; heading commands, speed-gated gait rewards, 0.05-1.0 noise range; 12,001 iterations | Outputs in `testudog_rough_teacher_v2/` |
| Run 3 (fine-tune) | not submitted | Step-aware foot lift (swing target rises with the step ahead, up to +10 cm); scattered boxes instead of the box grid, whose trench the robot would not cross | Prepared: task `Testudog-Velocity-Rough-Teacher-FT`, `cluster/finetune_rough_teacher.sbatch` |
| Fine-tune 4 | | Stairs-heavy mix | **`model_23996`**: the teacher the student was distilled from |
| Fine-tune 5 | 8282292 | See below | No gain; don't distill from it |

---

### Stage 2: student with a noisy height map

The student sees the same terrain as the teacher, but through a height map with the L2 lidar's noise (`mdp.noisy_height_scan`). It is trained by DAgger (rsl_rl's Distillation, GRU student) and then fine-tuned with PPO.

<p align="center">
  <img src="docs/media/presentation/teacher_vs_noisy_map.png" width="70%" alt="Exact height map seen by the teacher vs noisy map seen by the student">
</p>

**Code:** `rl/mjlab/env_cfg_student.py` (inputs and noise model), `rl/mjlab/distill.py`, `cluster/distill_student.sbatch`, evaluated with `cluster/eval_student_vs_teacher.sbatch`.

#### Results

Success rate across all terrains (the teacher scores 92 % with an exact map):

| Version | Full map noise | Clean map | Map blanked | Notes |
|---|:---:|:---:|:---:|---|
| 2a, distilled 3,000 it. | 90 % | 90 % | 77 % | Weakest: stairs up 10.3 cm (78 %), fast 12.8-14 cm descents (34 % falls at 0.8 m/s) |
| 2a, distilled 6,000 it. | 91 % | 92 % | 79 % | Copy loss levelled off (0.20 → 0.19): more distillation alone gives little |
| **2b, PPO fine-tune** ⭐ | **92 %** | **93 %** | **83 %** | Stairs down 14 cm 78 → 91 %; falls at 0.8 m/s 12-47 → 0-12 %. Still fails stairs up ≥ 12.8 cm |
| 2c, stairs fine-tune ❌ | 90 % | | | Worse: stops at the first riser and steps in place (stairs up 10.3 cm 100 → 22 %) |
| 2d, climb reward | 93 % | | | Small gain on 12.8 cm stairs up (16 → 38 %), but slow stair descents got much worse |

> 32 robots per terrain tile, so differences under about 15 points are noise.

<details>
<summary><b>Details: every Stage 2 run</b> (jobs, checkpoints, per-terrain numbers)</summary>

**2a: distillation** (job 8069221, 3,000 iterations from teacher `model_23996`)
- Checkpoint `testudog_student/2026-10-29_20-44-08/model_2999.pt` (copy in `runs/testudog_student/`).
- Eval job 8073037 (`runs/eval/*_8073037.json`).
- Continued to 6,000 iterations at full map noise (job 8095715): `testudog_student/2026-11-01_01-07-10/model_5998.pt`, eval job 8106466. Stairs up 10.3 cm 78 → 88 %; stairs down 12.8 cm at 0.5 m/s 94 → 84 %.

**2b: student PPO fine-tune** ⭐ (job 8107032, 3,000 iterations, ~3 h, started 2026-11-01)
- Task `Testudog-Velocity-Rough-Student-PPO`: fine-tune 4's stairs-heavy terrain mix, student inputs at full map noise.
- Warm start `testudog_student_ppo/warmstart/model_0.pt`, made by `rl/mjlab/student_to_ppo.py`: `model_5998` as the GRU actor plus the teacher's critic.
- Run with `cluster/finetune_rough_teacher.sbatch`, `TASK=Testudog-Velocity-Rough-Student-PPO,WARMSTART=model_0.pt`.
- Result `testudog_student_ppo/2026-11-01_15-16-28/model_2999.pt`, eval job 8112667.
- Stairs up 12.8 cm still 16 %, 14 cm 0 %. Exploration noise grew 0.10 → 0.48 during training (evals use the mean action).

**2c: stairs fine-tune** ❌ (job 8147025, from 2b, started 2026-11-03)
- *Diagnosis:* 12.8 cm steps up succeed 0 / 16 / 53 % at 0.3 / 0.5 / 0.8 m/s, so the robot climbs on momentum. Swing height doesn't grow before taller steps, and neither motor torque nor leg reach is the limit.
- *Fixes tried:* swing-arc reward kept on while a step ≥ 4 cm is ahead; 40 % slow, straight commands on stair tiles (0.15-0.5 m/s, `rl/mjlab/commands.py`); raw actions past ±1 penalised (knees ran bang-bang at about ±5); action clip moved into the action term; exploration noise capped at 0.3.
- *Result:* `testudog_student_stairs/2026-11-03_15-13-58/model_5998.pt`, eval job 8150891. Stairs up 12.8 cm at 0.8 m/s 53 → 3 %. Lifting the gate brought back run 1's trotting in place. Knee at the clip 95 → 81 %.
- The task (`Testudog-Velocity-Rough-Student-Stairs`) has since been removed.

**2d: climb reward** (2026-11-04, 3,000 iterations each from 2b)
- `env_cfg_student.testudog_student_climb_env_cfg` adds `mdp.climb_progress`: it pays only for new height the stance feet reach, so stepping in place earns nothing. It keeps the in-env action clip and penalty and drops 2c's ungated swing reward.
- Two runs: `Testudog-Velocity-Rough-Student-Climb` (job 8167286) and `...-Climb-Slow` (job 8167288, adds 40 % slow commands on stairs). Outputs in `testudog_student_climb{,_slow}/2026-11-04_20-19-00/model_5998.pt`; eval jobs 8180112 / 8180115.
- Stairs up 12.8 cm at 0.5 m/s 16 → 38 % / 34 %; 14 cm still 0-3 %; at 0.3 m/s 12.8 cm still 0-3 %, so slow training commands didn't teach a slow climb.
- Costs: slow stairs down 12.8-14 cm 50 → 3-16 % (mostly stalls: distance 2.4-2.5 → 1.7-2.1 m; at 0.3 m/s a success needs 2.5 of the 3.0 m commanded, which exaggerates small slowdowns). Stairs down 14 cm at 0.5 m/s 91 → 78 % with 22 % falls (Climb), and more falls at 0.8 m/s.

</details>

---

### Stairs-up probes: is it the motors?

**No.** During climbs the knee and thigh sit at the 1.5 Nm motor cap, so we tested whether the motors limit steps of 12.8-14 cm. Two 1,000-iteration runs from `model_23996` were trained on 10-15 cm stairs up only (`env_cfg_rough.testudog_rough_teacher_probe_env_cfg`), one with the real motors and one with 1.5x torque.

| Stairs up | `model_23996` | Probe, real motors | Probe, 1.5x torque |
|---|:---:|:---:|:---:|
| 12.8 cm at 0.5 m/s | 19 % | **72 %** | 53 % |
| 14 cm at 0.5 m/s | 0 % | **44 %** | 38 % |
| 12.8 cm at 0.8 m/s | 38 % | **94 %** (falls 41 → 6 %) | |
| 14 cm at 0.8 m/s | 16 % | **72 %** | |

- 28 minutes of training on tall stairs taught the real-motor teacher to climb. Extra torque didn't help, and 1.5x torque alone even hurt `model_23996` (19 → 6 %).
- **Conclusion:** fine-tune 4 failed for lack of training time on tall steps, not torque.
- Cost: stairs down got worse (14 cm at 0.5 m/s 88 → 72 %, falls 12 → 25 %).

<details>
<summary>Jobs and files</summary>

- Tasks `Testudog-Velocity-Rough-Teacher-Probe` (job 8281279) and `...-Probe-Strong` (job 8281281).
- Evaluated with `cluster/eval_stairs_compare.sbatch` (`TASK=ft2_strong` for the strong one) beside `model_23996` on the same motors.
- `evaluate.py` now also reports `rise_m`, the highest the base got above its start (on stairs, rise ÷ step height = steps climbed).
- Checkpoints `runs/testudog_rough_teacher_probe{,_strong}/model_24995.pt`. Results `runs/eval/stairs_*_8281676.json` (real motors) and `*_8281678.json` (1.5x).

</details>

---

### Turning and navigation

<p align="center">
  <img src="docs/media/presentation/4_astar_planner_around_wall.gif" width="49%" alt="With the planner: goes around the wall">
  <img src="docs/media/presentation/5_no_planner_hits_wall.gif" width="49%" alt="Without the planner: walks into the wall">
</p>
<p align="center"><sub>With the A* planner (left) vs driving straight at the goal (right).</sub></p>

The planner in `testudog/nav/` runs on top of the Stage 2b student (`rl/mjlab/nav_course.py`, 6 robots per tile, 30 s per run):

| Course | Planner | Straight at goal |
|---|:---:|:---:|
| **Overall reached** | **83 %** (12 % fell) | 53 % (40 % fell) |
| Pillars and mixed blocks | 83-100 % | 17-67 % |
| Gentle hills (7-15°) | 83-100 % | 83-100 % |
| Steep hills (22-28°) | 0 % (67-83 % fell) | 0 % |

- **Steep hills:** the cost map lets them through (under 25° averaged over 0.6 m), but the walking policy never trained on curved hills that steep and falls.
- **Path length:** paths walked are 1.5-1.8x the straight distance, against 1.0-1.3x for the shortest path, because of turning overshoot.
- **Turning** (`rl/mjlab/eval_turning.py`, 8 robots per tile): almost no falls, but loose yaw tracking for both teacher and student. Turning in place reaches 83-111 % of the commanded angle on average (62-65 % of robots within ±25 %). A 90° corner reaches 28-183 % (10-11 % within ±25 %), because heading drifts once the yaw-rate command returns to 0. The planner corrects heading, so this costs path length rather than goals.

<details>
<summary>Files and setup</summary>

- Results: `runs/eval/nav_*_student_ppo_2999.json` and `runs/eval/turning_*.json` (rows 3/6/9).
- `--mode straight` drives straight at the goal for comparison.
- Hill tiles need `sim.nconmax` 256: at the teacher's 96, MuJoCo Warp crashed on the CPU.

</details>

---

### Teacher fine-tune 5 (run 7) ❌

<p align="center">
  <img src="docs/media/readme/teacher_hills.gif" width="70%" alt="Teacher on wave hills">
</p>
<p align="center"><sub>Teacher <code>model_23996</code> on the wave hills added in fine-tune 5.</sub></p>

**Result: no gain; don't distill from it.** Started from the probe's `model_24995`, it used fine-tune 4's mix plus wave hills (10 % of tiles), doubled the yaw-tracking weight (1 → 2) and set stairs-up rows to 6-15 cm.

| | `model_23996` | FT5 `model_27994` |
|---|:---:|:---:|
| Overall with map, 0.5 m/s | 87 % | 85 % |
| Overall with map, 0.8 m/s | 87 % | 87 % |
| Hills, 0.5 / 0.8 m/s | 37 % / 35 % | 40 % / 41 % (22-98 % falls from row 1 up) |
| Stairs up, 0.5 m/s | 64 % | **48 %** (the probe's climbing was lost in the mixed curriculum) |
| Turning within ±25 %: spin / arc / corner | 60 / 28 / 10 % | 60 / 30 / 9 % |

<details>
<summary>Jobs and files</summary>

- Task `Testudog-Velocity-Rough-Teacher-FT5` (`env_cfg_rough.testudog_rough_teacher_ft5_env_cfg`); same actions and observations as fine-tune 4, so `model_24995` loads unchanged.
- An earlier version from `model_23996` with the climb reward and an in-env action clip was submitted (smoke 8282217), then replaced before its full run: the probes showed neither is needed.
- Full run 8282292 finished as `model_27994` (reward 86; hills curriculum level 3.3 → 2.2).
- Evaluated beside `model_23996` in the FT5 task: jobs 8319119-8319129, `runs/eval/model_2{3996,7994}_v*_8319*.json`, `turning_model_*_83191*.json`.

</details>

---

### Next: real L2 height map on the robot ⬜

Driver, odometry and elevation mapping: not started.
