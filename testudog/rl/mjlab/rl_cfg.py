from __future__ import annotations

from dataclasses import replace

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def testudog_velocity_ppo_cfg(
    *,
    experiment_name: str = "testudog_velocity",
    max_iterations: int = 10001,
    std_range: tuple[float, float] | None = None,
) -> RslRlOnPolicyRunnerCfg:
    distribution = {
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
    }
    if std_range is not None:
        # Bounds the exploration noise both ways; the entropy bonus alone let it
        # creep up (Isaac Lab runs, agents.py; mjlab rough run 1: 0.19 -> 0.33).
        distribution["std_range"] = std_range
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg=distribution,
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        seed=42,
        experiment_name=experiment_name,
        logger="tensorboard",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=max_iterations,
        clip_actions=1.0,
        wandb_tags=("testudog", "velocity", "voltage-dcmotor"),
        upload_model=False,
    )


def testudog_student_ppo_cfg(*, experiment_name: str, max_iterations: int) -> RslRlOnPolicyRunnerCfg:
    """PPO for the distilled student: the actor is its GRU network (distill.py's
    student block, so the weights load as they are), the critic the teacher's MLP.
    A lower first learning rate so the copied policy is not knocked off course
    while the value function adjusts to the student; the adaptive schedule takes
    over from there."""
    cfg = testudog_velocity_ppo_cfg(experiment_name=experiment_name, max_iterations=max_iterations,
                                    std_range=(0.05, 1.0))
    cfg.actor = replace(
        cfg.actor,
        class_name="RNNModel",
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
        distribution_cfg={**cfg.actor.distribution_cfg, "init_std": 0.1},
    )
    cfg.algorithm = replace(cfg.algorithm, learning_rate=3.0e-4)
    cfg.wandb_tags = ("testudog", "student", "ppo")
    return cfg


def testudog_student_climb_ppo_cfg(*, experiment_name: str, max_iterations: int) -> RslRlOnPolicyRunnerCfg:
    """Student PPO for the climbing fine-tune. The env clips the action itself
    (env_cfg_student.testudog_student_climb_env_cfg), so rsl_rl must not, or the
    over-clip penalty never sees the raw output. The exploration noise grew from
    0.10 to 0.48 in Stage 2b; capped at 0.3 here."""
    cfg = testudog_student_ppo_cfg(experiment_name=experiment_name, max_iterations=max_iterations)
    cfg.actor = replace(cfg.actor, distribution_cfg={**cfg.actor.distribution_cfg, "std_range": (0.05, 0.3)})
    cfg.clip_actions = None
    return cfg
