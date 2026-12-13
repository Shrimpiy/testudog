"""Registers the Testudog task with mjlab so ``train_mjlab.py`` can find it by name."""

from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task

from testudog.rl.mjlab.env_cfg import testudog_velocity_env_cfg
from testudog.rl.mjlab.env_cfg_rough import (
    testudog_rough_teacher_env_cfg,
    testudog_rough_teacher_ft2_env_cfg,
    testudog_rough_teacher_ft3_env_cfg,
    testudog_rough_teacher_ft4_env_cfg,
    testudog_rough_teacher_ft5_env_cfg,
    testudog_rough_teacher_ft_env_cfg,
    PROBE_TORQUE_SCALE,
    testudog_rough_teacher_probe_env_cfg,
    testudog_rough_teacher_probe_hills_env_cfg,
)
from testudog.rl.mjlab.env_cfg_student import testudog_student_climb_env_cfg, testudog_student_ppo_env_cfg
from testudog.rl.mjlab.rl_cfg import (
    testudog_student_climb_ppo_cfg,
    testudog_student_ppo_cfg,
    testudog_velocity_ppo_cfg,
)
from testudog.rl.mjlab.tracking_go1 import (
    go1_dog_ppo_cfg,
    go1_dog_tracking_env_cfg,
    go1_dog_warm_start_velocity_env_cfg,
)
from testudog.rl.mjlab.tracking_testudog import (
    testudog_dog_hills_env_cfg,
    testudog_dog_tall_stairs_env_cfg,
    testudog_dog_ready_env_cfg,
    testudog_dog_noisy_map_env_cfg,
    testudog_dog_tracking_env_cfg,
    testudog_dog_warm_start_rough_env_cfg,
)
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

TASK_ID = "Testudog-Velocity-Flat"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=testudog_velocity_env_cfg(play=False),
    play_env_cfg=testudog_velocity_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(experiment_name="testudog_velocity_flat"),
    runner_cls=None,
)

register_mjlab_task(
    task_id="Testudog-Velocity-Flat-Primitive",
    env_cfg=testudog_velocity_env_cfg(play=False, primitive=True),
    play_env_cfg=testudog_velocity_env_cfg(play=True, primitive=True),
    rl_cfg=testudog_velocity_ppo_cfg(experiment_name="testudog_velocity_flat_primitive"),
    runner_cls=None,
)

# Stage 1 of the perceptive policy: privileged teacher on generated terrain.
ROUGH_TEACHER_TASK_ID = "Testudog-Velocity-Rough-Teacher"

register_mjlab_task(
    task_id=ROUGH_TEACHER_TASK_ID,
    env_cfg=testudog_rough_teacher_env_cfg(play=False),
    play_env_cfg=testudog_rough_teacher_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(
        experiment_name="testudog_rough_teacher_v2", max_iterations=12001, std_range=(0.05, 1.0)
    ),
    runner_cls=None,
)

# Stage 1 fine-tune (run 3): run 2's final checkpoint with a step-aware foot lift
# and scattered boxes in place of the box grid.
ROUGH_TEACHER_FT_TASK_ID = "Testudog-Velocity-Rough-Teacher-FT"

register_mjlab_task(
    task_id=ROUGH_TEACHER_FT_TASK_ID,
    env_cfg=testudog_rough_teacher_ft_env_cfg(play=False),
    play_env_cfg=testudog_rough_teacher_ft_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(
        experiment_name="testudog_rough_teacher_ft", max_iterations=3001, std_range=(0.05, 1.0)
    ),
    runner_cls=None,
)

# Stage 1 fine-tune 2 (run 4): per-joint action scale (hip 0.25, thigh 0.5, knee
# 0.8 rad) so the feet can reach 10-14 cm steps. Warm-start from a 0.25-scale
# checkpoint converted with testudog.rl.mjlab.rescale_actions.
ROUGH_TEACHER_FT2_TASK_ID = "Testudog-Velocity-Rough-Teacher-FT2"

register_mjlab_task(
    task_id=ROUGH_TEACHER_FT2_TASK_ID,
    env_cfg=testudog_rough_teacher_ft2_env_cfg(play=False),
    play_env_cfg=testudog_rough_teacher_ft2_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(
        experiment_name="testudog_rough_teacher_ft2", max_iterations=3001, std_range=(0.05, 1.0)
    ),
    runner_cls=None,
)

# Stage 1 fine-tune 3 (run 5): fine-tune 2's checkpoint, same wider range, no ramp.
ROUGH_TEACHER_FT3_TASK_ID = "Testudog-Velocity-Rough-Teacher-FT3"

register_mjlab_task(
    task_id=ROUGH_TEACHER_FT3_TASK_ID,
    env_cfg=testudog_rough_teacher_ft3_env_cfg(play=False),
    play_env_cfg=testudog_rough_teacher_ft3_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(
        experiment_name="testudog_rough_teacher_ft3", max_iterations=3001, std_range=(0.05, 1.0)
    ),
    runner_cls=None,
)

# Stage 1 fine-tune 4 (run 6): stairs-heavy terrain mix, from fine-tune 3's model_20997.
ROUGH_TEACHER_FT4_TASK_ID = "Testudog-Velocity-Rough-Teacher-FT4"

register_mjlab_task(
    task_id=ROUGH_TEACHER_FT4_TASK_ID,
    env_cfg=testudog_rough_teacher_ft4_env_cfg(play=False),
    play_env_cfg=testudog_rough_teacher_ft4_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(
        experiment_name="testudog_rough_teacher_ft4", max_iterations=3001, std_range=(0.05, 1.0)
    ),
    runner_cls=None,
)

# Stage 1 fine-tune 5 (run 7): hills, yaw tracking, taller stairs up, from the stairs-up probe's model_24995.
ROUGH_TEACHER_FT5_TASK_ID = "Testudog-Velocity-Rough-Teacher-FT5"

register_mjlab_task(
    task_id=ROUGH_TEACHER_FT5_TASK_ID,
    env_cfg=testudog_rough_teacher_ft5_env_cfg(play=False),
    play_env_cfg=testudog_rough_teacher_ft5_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(
        experiment_name="testudog_rough_teacher_ft5", max_iterations=3001, std_range=(0.05, 1.0)
    ),
    runner_cls=None,
)

# Stairs-up probes from fine-tune 4's model_23996: real motors, and 1.5x torque.
for _task_id, _experiment, _scale in (
    ("Testudog-Velocity-Rough-Teacher-Probe", "testudog_rough_teacher_probe", 1.0),
    ("Testudog-Velocity-Rough-Teacher-Probe-Strong", "testudog_rough_teacher_probe_strong", PROBE_TORQUE_SCALE),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=testudog_rough_teacher_probe_env_cfg(play=False, torque_scale=_scale),
        play_env_cfg=testudog_rough_teacher_probe_env_cfg(play=True, torque_scale=_scale),
        rl_cfg=testudog_velocity_ppo_cfg(experiment_name=_experiment, max_iterations=1001, std_range=(0.05, 1.0)),
        runner_cls=None,
    )

# Hills probe from fine-tune 4's model_23996: wave hills only, 1,000 iterations.
register_mjlab_task(
    task_id="Testudog-Velocity-Rough-Teacher-Probe-Hills",
    env_cfg=testudog_rough_teacher_probe_hills_env_cfg(play=False),
    play_env_cfg=testudog_rough_teacher_probe_hills_env_cfg(play=True),
    rl_cfg=testudog_velocity_ppo_cfg(
        experiment_name="testudog_rough_teacher_probe_hills", max_iterations=1001, std_range=(0.05, 1.0)
    ),
    runner_cls=None,
)

# Stage 2b: the distilled student, trained further by PPO with its own noisy map.
# Warm start: testudog.rl.mjlab.student_to_ppo (student actor + teacher critic).
STUDENT_PPO_TASK_ID = "Testudog-Velocity-Rough-Student-PPO"

register_mjlab_task(
    task_id=STUDENT_PPO_TASK_ID,
    env_cfg=testudog_student_ppo_env_cfg(play=False),
    play_env_cfg=testudog_student_ppo_env_cfg(play=True),
    rl_cfg=testudog_student_ppo_cfg(experiment_name="testudog_student_ppo", max_iterations=3001),
    runner_cls=None,
)

# Stage 2c: climbing fine-tune of the PPO student (reward for height gained,
# over-clip penalty), without and with slow straight commands on stairs, to tell
# their effects apart. Warm start: Stage 2b's checkpoint as it is.
STUDENT_CLIMB_TASK_ID = "Testudog-Velocity-Rough-Student-Climb"

register_mjlab_task(
    task_id=STUDENT_CLIMB_TASK_ID,
    env_cfg=testudog_student_climb_env_cfg(play=False),
    play_env_cfg=testudog_student_climb_env_cfg(play=True),
    rl_cfg=testudog_student_climb_ppo_cfg(experiment_name="testudog_student_climb", max_iterations=3000),
    runner_cls=None,
)

register_mjlab_task(
    task_id=f"{STUDENT_CLIMB_TASK_ID}-Slow",
    env_cfg=testudog_student_climb_env_cfg(play=False, slow_commands=True),
    play_env_cfg=testudog_student_climb_env_cfg(play=True, slow_commands=True),
    rl_cfg=testudog_student_climb_ppo_cfg(experiment_name="testudog_student_climb_slow", max_iterations=3000),
    runner_cls=None,
)

# Dog motion on the Unitree Go1 (testudog.retarget): stage 1 tracks the retargeted
# clip, stage 2 learns velocity following warm-started from it (warm_start.py).
# Point both at a clip with --env.commands.motion.motion-file <npz>.
register_mjlab_task(
    task_id="Testudog-Go1-DogTracking",
    env_cfg=go1_dog_tracking_env_cfg(play=False),
    play_env_cfg=go1_dog_tracking_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="go1_dog_tracking", max_iterations=10000),
    runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
    task_id="Testudog-Go1-DogWarmStart-Velocity",
    env_cfg=go1_dog_warm_start_velocity_env_cfg(play=False),
    play_env_cfg=go1_dog_warm_start_velocity_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="go1_dog_warm_start_velocity", max_iterations=5000),
    runner_cls=MotionTrackingOnPolicyRunner,  # mjlab's train passes motion args to any task with a motion command
)

# Dog motion on Testudog itself (testudog.retarget, --robot testudog): track the clip.
register_mjlab_task(
    task_id="Testudog-DogTracking",
    env_cfg=testudog_dog_tracking_env_cfg(play=False),
    play_env_cfg=testudog_dog_tracking_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="testudog_dog_tracking", max_iterations=3000),
    runner_cls=MotionTrackingOnPolicyRunner,
)

# Then rough-terrain velocity following, warm-started from it (warm_start.py).
register_mjlab_task(
    task_id="Testudog-DogWarmStart-Rough",
    env_cfg=testudog_dog_warm_start_rough_env_cfg(play=False),
    play_env_cfg=testudog_dog_warm_start_rough_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="testudog_dog_warm_start_rough", max_iterations=6000),
    runner_cls=MotionTrackingOnPolicyRunner,
)
# Then the same task with the L2-style noisy, delayed height map, resumed from it.
register_mjlab_task(
    task_id="Testudog-DogWarmStart-Rough-NoisyMap",
    env_cfg=testudog_dog_noisy_map_env_cfg(play=False),
    play_env_cfg=testudog_dog_noisy_map_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="testudog_dog_noisy_map", max_iterations=3000),
    runner_cls=MotionTrackingOnPolicyRunner,
)

# Then ready for hardware: action latency, a torque penalty and standing still, resumed from it.
register_mjlab_task(
    task_id="Testudog-DogReady",
    env_cfg=testudog_dog_ready_env_cfg(play=False),
    play_env_cfg=testudog_dog_ready_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="testudog_dog_ready", max_iterations=3000),
    runner_cls=MotionTrackingOnPolicyRunner,
)

# The same with long, smooth hills and valleys added to the terrain, resumed from DogReady.
register_mjlab_task(
    task_id="Testudog-DogReady-Hills",
    env_cfg=testudog_dog_hills_env_cfg(play=False),
    play_env_cfg=testudog_dog_hills_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="testudog_dog_hills", max_iterations=3000),
    runner_cls=MotionTrackingOnPolicyRunner,
)

# DogReady with half its torque penalty and 10-15 cm stairs up added, resumed from DogReady.
register_mjlab_task(
    task_id="Testudog-DogReady-TallStairs",
    env_cfg=testudog_dog_tall_stairs_env_cfg(play=False),
    play_env_cfg=testudog_dog_tall_stairs_env_cfg(play=True),
    rl_cfg=go1_dog_ppo_cfg(experiment_name="testudog_dog_tall_stairs", max_iterations=1000),
    runner_cls=MotionTrackingOnPolicyRunner,
)
