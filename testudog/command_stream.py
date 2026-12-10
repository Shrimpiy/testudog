"""Stream 50 Hz policy targets to the motors as faster MIT commands (pure torch).

The policy produces a joint-position target every policy period. The motor
link sends commands at ``command_hz`` (e.g. 200 Hz), so each policy period
holds ``ticks_per_policy`` command ticks. What each tick sends is decided by
an interpolator, chosen by name, so simulation and robot use the same code
while the on-robot scheme is still open:

    hold     the newest target from the first tick (zero-order hold)
    linear   a ramp from the last sent target to the new one over
             ``ramp_ticks`` ticks (default: one policy period)
    lowpass  first-order filter toward the new target, time constant
             ``time_constant_s``

With ``velocity_feedforward``, each tick also carries a velocity target for the
MIT law (tau = kp (p* - p) + kd (v* - v)): the rate at which the interpolated
command is moving (the ramp's slope for ``linear``, the filter's rate for
``lowpass``, zero for ``hold``). With v* = 0 a moving target makes the damping
term brake the motion it commands, and each 5 ms step of the ramp kicks the
position term; the feed-forward removes the braking and shrinks the kicks.

``delay_ticks`` models the latency between the policy output and the first
tick that can use it (inference + bus); before that, ticks repeat the previous
command. All interpolators start from the last *sent* command, so the stream
is continuous even when a new target arrives mid-ramp.

Add a scheme by subclassing :class:`Interpolator` and registering it in
``INTERPOLATORS``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


@dataclass
class StreamCfg:
    command_hz: float = 200.0
    policy_hz: float = 50.0
    interpolation: str = "linear"
    ramp_ticks: int | None = None  # linear: ticks to reach the target (None = ticks_per_policy)
    time_constant_s: float = 0.01  # lowpass
    delay_ticks: tuple[int, int] = (0, 0)  # inclusive range, sampled per env on reset
    velocity_feedforward: bool = False  # also send the command's rate as the MIT velocity target

    @property
    def ticks_per_policy(self) -> int:
        ticks = self.command_hz / self.policy_hz
        if not math.isclose(ticks, round(ticks)):
            raise ValueError("command_hz must be an integer multiple of policy_hz")
        return round(ticks)


class Interpolator:
    """Maps (last sent command, new target, tick index) -> command for this tick."""

    def __init__(self, cfg: StreamCfg):
        self.cfg = cfg

    def command(self, start: torch.Tensor, goal: torch.Tensor, tick: torch.Tensor) -> torch.Tensor:
        """``tick`` is (num_envs, 1): ticks since the target became usable, from 1."""
        raise NotImplementedError

    def velocity(self, start: torch.Tensor, goal: torch.Tensor, tick: torch.Tensor) -> torch.Tensor:
        """Rate [unit/s] at which the command moves after this tick, until the next one."""
        return torch.zeros_like(start)


class HoldInterpolator(Interpolator):
    def command(self, start, goal, tick):
        return goal.expand_as(start)


class LinearInterpolator(Interpolator):
    def command(self, start, goal, tick):
        ramp = self.cfg.ramp_ticks or self.cfg.ticks_per_policy
        alpha = torch.clamp(tick / ramp, 0.0, 1.0)
        return start + alpha * (goal - start)

    def velocity(self, start, goal, tick):
        ramp = self.cfg.ramp_ticks or self.cfg.ticks_per_policy
        slope = (goal - start) * (self.cfg.command_hz / ramp)
        if ramp >= self.cfg.ticks_per_policy:
            # The ramp spans the policy period: after its last tick the command
            # steps on toward the next target, so the staircase keeps its slope.
            # (v* = 0 there kicks the joint with kd * slope every policy step.)
            return slope
        return torch.where(tick < ramp, slope, torch.zeros_like(slope))


class LowpassInterpolator(Interpolator):
    """Exact first-order response to a step at the start of the period."""

    def command(self, start, goal, tick):
        decay = torch.exp(-tick / (self.cfg.command_hz * self.cfg.time_constant_s))
        return goal + (start - goal) * decay

    def velocity(self, start, goal, tick):
        return (goal - self.command(start, goal, tick)) / self.cfg.time_constant_s


INTERPOLATORS: dict[str, type[Interpolator]] = {
    "hold": HoldInterpolator,
    "linear": LinearInterpolator,
    "lowpass": LowpassInterpolator,
}


@dataclass
class CommandStream:
    """Per-env streaming state. Call ``new_target`` once per policy step and
    ``tick`` once per command tick; ``tick`` returns the command to send."""

    cfg: StreamCfg
    num_envs: int
    num_joints: int
    device: str | torch.device = "cpu"
    _interp: Interpolator = field(init=False)

    def __post_init__(self):
        if self.cfg.interpolation not in INTERPOLATORS:
            raise ValueError(f"unknown interpolation {self.cfg.interpolation!r}; one of {sorted(INTERPOLATORS)}")
        lo, hi = self.cfg.delay_ticks
        if not 0 <= lo <= hi < self.cfg.ticks_per_policy:
            raise ValueError("delay_ticks must lie in [0, ticks_per_policy)")
        self._interp = INTERPOLATORS[self.cfg.interpolation](self.cfg)
        shape = (self.num_envs, self.num_joints)
        self.sent = torch.zeros(shape, device=self.device)
        self.start = torch.zeros(shape, device=self.device)
        self.goal = torch.zeros(shape, device=self.device)
        self.sent_velocity = torch.zeros(shape, device=self.device)
        self.ticks = torch.zeros((self.num_envs, 1), device=self.device)
        self.delay = torch.zeros((self.num_envs, 1), device=self.device)

    def reset(self, env_ids, command: torch.Tensor) -> None:
        """Start ``env_ids`` holding ``command`` and draw their latency."""
        self.sent[env_ids] = command
        self.start[env_ids] = command
        self.goal[env_ids] = command
        self.sent_velocity[env_ids] = 0.0
        self.ticks[env_ids] = 0.0
        lo, hi = self.cfg.delay_ticks
        n = self.sent[env_ids].shape[0]
        self.delay[env_ids] = torch.randint(lo, hi + 1, (n, 1), device=self.device).float()

    # Buffers are updated in place so they stay usable inside and outside
    # torch.inference_mode().
    def new_target(self, target: torch.Tensor) -> None:
        self.start.copy_(self.sent)
        self.goal.copy_(target)
        self.ticks.zero_()

    def tick(self) -> torch.Tensor:
        self.ticks += 1.0
        usable = self.ticks - self.delay
        command = self._interp.command(self.start, self.goal, usable)
        self.sent.copy_(torch.where(usable > 0, command, self.sent))
        if self.cfg.velocity_feedforward:
            # A delayed tick sends nothing new: the driver keeps the last (p*, v*).
            velocity = self._interp.velocity(self.start, self.goal, usable)
            self.sent_velocity.copy_(torch.where(usable > 0, velocity, self.sent_velocity))
        return self.sent
