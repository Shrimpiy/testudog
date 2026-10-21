"""Isaac Lab tasks for Testudog. Imported through the ``isaaclab.tasks`` entry point.

Only registration happens here; the configs import Isaac Lab lazily, when the
task is created.
"""

import gymnasium as gym

TASK_ID = "Testudog-Velocity-Flat-Primitive"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TestudogFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:TestudogFlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

STREAM_TASK_ID = "Testudog-Velocity-Flat-Primitive-Stream200"

gym.register(
    id=STREAM_TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TestudogFlatStreamEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:TestudogFlatStreamPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

GAIT_TASK_ID = "Testudog-Velocity-Flat-Primitive-Gait"

gym.register(
    id=GAIT_TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TestudogFlatGaitEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:TestudogFlatGaitPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

for task_id, cfg, runner in (
    ("Testudog-Velocity-Flat-Primitive-GaitLift", "TestudogFlatGaitLiftEnvCfg", "TestudogFlatGaitLiftPPORunnerCfg"),
    (
        "Testudog-Velocity-Flat-Primitive-GaitLift-Finetune",
        "TestudogFlatGaitLiftFinetuneEnvCfg",
        "TestudogFlatGaitLiftPPORunnerCfg",
    ),
    ("Testudog-Velocity-Flat-Primitive-GaitLift-V2", "TestudogFlatGaitLiftV2EnvCfg", "TestudogFlatGaitLiftV2PPORunnerCfg"),
    (
        "Testudog-Velocity-Flat-Primitive-GaitLift-V2-Finetune",
        "TestudogFlatGaitLiftV2FinetuneEnvCfg",
        "TestudogFlatGaitLiftV2PPORunnerCfg",
    ),
):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:{runner}",
            "default_agent": "rsl_rl",
        },
    )

# Stage 1 of the perceptive policy: privileged teacher on generated terrain.
ROUGH_TEACHER_TASK_ID = "Testudog-Velocity-Rough-Primitive-Teacher"

gym.register(
    id=ROUGH_TEACHER_TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_rough:TestudogRoughTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:TestudogRoughTeacherPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
