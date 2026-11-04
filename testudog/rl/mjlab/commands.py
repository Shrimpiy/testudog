"""Velocity command with extra slow, straight commands on chosen terrains.

The rough-terrain policies climb 12.8 cm steps only with speed (0 % at 0.3 m/s,
53 % at 0.8 m/s): they carry over on momentum instead of lifting the feet. mjlab's
forward-only commands are never slower than 0.3 m/s, so a slow straight climb
is rare in training. This command keeps mjlab's sampling and then, on robots
standing on ``slow_terrains``, replaces a ``slow_prob`` share of the commands
with a straight forward speed drawn from ``slow_lin_vel_x``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg


class SlowOnTerrainVelocityCommand(UniformVelocityCommand):
    cfg: SlowOnTerrainVelocityCommandCfg

    def __init__(self, cfg: SlowOnTerrainVelocityCommandCfg, env):
        super().__init__(cfg, env)
        names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
        self._slow_types = torch.tensor([names.index(n) for n in cfg.slow_terrains], device=self.device)
        self._terrain = env.scene.terrain

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        on_slow = torch.isin(self._terrain.terrain_types[env_ids], self._slow_types)
        pick = on_slow & (torch.rand(len(env_ids), device=self.device) < self.cfg.slow_prob)
        ids = env_ids[pick]
        if len(ids) == 0:
            return
        lo, hi = self.cfg.slow_lin_vel_x
        self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(lo, hi)
        self.vel_command_b[ids, 1:] = 0.0
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_heading_env[ids] = False
        self.is_standing_env[ids] = False
        self.is_world_env[ids] = False
        self.is_forward_env[ids] = True


@dataclass(kw_only=True)
class SlowOnTerrainVelocityCommandCfg(UniformVelocityCommandCfg):
    slow_terrains: tuple[str, ...] = ("stairs_up", "stairs_down")
    slow_prob: float = 0.4
    slow_lin_vel_x: tuple[float, float] = (0.15, 0.5)

    def build(self, env) -> SlowOnTerrainVelocityCommand:
        return SlowOnTerrainVelocityCommand(self, env)
