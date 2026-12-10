from __future__ import annotations

from dataclasses import dataclass

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


@dataclass(kw_only=True)
class OrderedJointPositionActionCfg(JointPositionActionCfg):
    """Joint-position action that keeps policy slots in the requested order.

    MJLab's joint action path resolves actuator-backed joints in model order even
    when ``preserve_order=True`` is set. Testudog's new MJCF joint tree order is
    different from the public policy/deployment joint order, so action slots must
    be resolved directly by joint name.
    """

    def build(self, env):
        return OrderedJointPositionAction(self, env)


class OrderedJointPositionAction(JointPositionAction):
    def _find_targets(self, cfg) -> tuple[list[int], list[str]]:
        return self._entity.find_joints(cfg.actuator_names, preserve_order=True)
