"""RSL-RL PPO actor-critic for the Isaac Lab task; same values as testudog/rl/mjlab/rl_cfg.py."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class TestudogFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    num_steps_per_env = 24
    max_iterations = 10001
    save_interval = 100
    experiment_name = "testudog_velocity_flat_primitive"
    clip_actions = 1.0
    logger = "tensorboard"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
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
    )


@configclass
class TestudogFlatStreamPPORunnerCfg(TestudogFlatPPORunnerCfg):
    """Same PPO, with the exploration noise kept bounded.

    In the first Isaac Lab run the action std grew from 0.2 to 2.6: actions are
    clipped to [-1, 1], so noise beyond the clip costs no reward while the
    entropy bonus keeps rewarding it. A smaller bonus and a std ceiling stop that.
    """

    experiment_name = "testudog_velocity_flat_stream200"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.001
        self.actor.distribution_cfg.std_range = (0.01, 1.0)


@configclass
class TestudogFlatGaitPPORunnerCfg(TestudogFlatStreamPPORunnerCfg):
    experiment_name = "testudog_velocity_flat_gait"


@configclass
class TestudogFlatGaitLiftPPORunnerCfg(TestudogFlatStreamPPORunnerCfg):
    """Exploration kept inside a band, not just capped.

    With entropy_coef 0.001 the taller home pose (control_law HOME) never learned
    to walk: the std fell from 0.5 to 0.04 in 500 iterations while the robot was
    still falling, and the policy settled on stepping in place (xy speed error
    stuck at ~0.24 m/s; walking runs reach < 0.1 by iteration 300). The original
    entropy bonus keeps it exploring; the std range bounds it both ways.
    """

    experiment_name = "testudog_velocity_flat_gait_lift"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.005
        self.actor.distribution_cfg.std_range = (0.05, 1.0)


@configclass
class TestudogFlatGaitLiftV2PPORunnerCfg(TestudogFlatGaitLiftPPORunnerCfg):
    experiment_name = "testudog_velocity_flat_gait_lift_v2"


@configclass
class TestudogRoughTeacherPPORunnerCfg(TestudogFlatGaitLiftV2PPORunnerCfg):
    """Stage 1 teacher (env_cfg_rough.py): the actor reads the 56-dim proprio
    vector, then the exact height scan (493), then privileged state (26).

    Same MLP and PPO as the flat gait. Terrain needs more iterations: the
    curriculum takes most envs to the top rows only after several thousand.
    """

    experiment_name = "testudog_rough_teacher"
    max_iterations = 12001
    obs_groups = {
        "actor": ["policy", "height_scan", "privileged"],
        "critic": ["critic", "height_scan", "privileged"],
    }
