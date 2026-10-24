"""Convert a policy checkpoint to a new per-joint action scale without changing what it does.

    python -m testudog.rl.mjlab.rescale_actions model_14999.pt model_14999_ft2.pt \
        --old 0.25 --new hip=0.25 leg=0.5 knee=0.8

The joint target is q* = q_home + s_j * a_j. With r_j = s_old / s_new, the new
policy outputs a'_j = r_j * a_j and gets the same q*:

- actor output layer row j and bias j, and the action noise std j: times r_j;
- the previous action is also an input (``last_action``, slots 33-44 of the
  56-dim contract, actor and critic), so its normalizer is rescaled to keep the
  normalized input (x - mean) / (std + eps) identical: mean times r_j, and
  std + eps times r_j.

Behaviour is identical wherever the old policy stayed inside its [-1, 1] clip.
Where it pushed past the clip, the new scale lets the joint go further, which is
the point of widening it. The optimizer state is kept.
"""

from __future__ import annotations

import argparse
import re

import torch

from testudog.control_law import JOINT_ORDER
from testudog.rl import policy_contract as contract

# Slot of the first last_action value in the actor/critic input (policy_contract
# order: ang vel 3, gravity 3, command 3, joint pos 12, joint vel 12, last action 12).
LAST_ACTION_START = 3 + 3 + 3 + 2 * contract.NUM_JOINTS
NORMALIZER_EPS = 1e-2  # rsl_rl EmpiricalNormalization default


def joint_scales(patterns: dict[str, float]) -> torch.Tensor:
    """Per-action scale in JOINT_ORDER, from {joint-name suffix: scale}."""
    scales = []
    for name in JOINT_ORDER:
        hits = [s for key, s in patterns.items() if re.fullmatch(rf".*{key}", name)]
        if len(hits) != 1:
            raise ValueError(f"{name}: {len(hits)} scale patterns match")
        scales.append(hits[0])
    return torch.tensor(scales)


def rescale(checkpoint: dict, ratio: torch.Tensor) -> dict:
    """Apply a'_j = ratio_j * a_j to a rsl_rl checkpoint in place; returns it."""
    actor = checkpoint["actor_state_dict"]
    out_w, out_b = _output_layer(actor)
    actor[out_w] = actor[out_w] * ratio[:, None]
    actor[out_b] = actor[out_b] * ratio
    actor["distribution.std_param"] = actor["distribution.std_param"] * ratio
    sl = slice(LAST_ACTION_START, LAST_ACTION_START + len(ratio))
    for part in ("actor_state_dict", "critic_state_dict"):
        sd = checkpoint[part]
        sd["obs_normalizer._mean"][0, sl] *= ratio
        std = ratio * (sd["obs_normalizer._std"][0, sl] + NORMALIZER_EPS) - NORMALIZER_EPS
        sd["obs_normalizer._std"][0, sl] = std
        sd["obs_normalizer._var"][0, sl] = std**2
    return checkpoint


def _output_layer(actor: dict) -> tuple[str, str]:
    """Keys of the last Linear layer of the actor MLP (the 12 action means)."""
    layers = sorted(
        (int(k.split(".")[1]), k) for k in actor if k.startswith("mlp.") and k.endswith(".weight")
    )
    weight = layers[-1][1]
    if actor[weight].shape[0] != contract.NUM_ACTIONS:
        raise ValueError(f"{weight} has {actor[weight].shape[0]} outputs, expected {contract.NUM_ACTIONS}")
    return weight, weight.replace(".weight", ".bias")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--old", type=float, required=True, help="the checkpoint's scale, same for every joint")
    parser.add_argument("--new", nargs="+", required=True, help="new scales as suffix=value, e.g. knee=0.8")
    args = parser.parse_args()

    new = joint_scales({k: float(v) for k, v in (item.split("=") for item in args.new)})
    ratio = args.old / new
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    torch.save(rescale(checkpoint, ratio), args.out)
    print(f"wrote {args.out}; per-joint ratio s_old/s_new: {[round(r, 4) for r in ratio.tolist()]}")


if __name__ == "__main__":
    main()
