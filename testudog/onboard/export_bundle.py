"""Turn the exported ONNX into the numpy bundle the robot loads. Development only.

    python -m testudog.onboard.export_bundle runs/testudog_dog_ready_2026-11-04/2026-11-04_20-19-00.onnx
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np
import onnx
from onnx import numpy_helper

from testudog.control_law import JOINT_ORDER
from testudog.onboard import contract
from testudog.onboard.policy import DEFAULT_BUNDLE
from testudog.rl.control import MJLAB_SCENE_XML


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("onnx_file")
    parser.add_argument("--out", default=str(DEFAULT_BUNDLE))
    args = parser.parse_args()

    graph = onnx.load(args.onnx_file)
    meta = {p.key: p.value for p in graph.metadata_props}
    tensors = {t.name: numpy_helper.to_array(t) for t in graph.graph.initializer}

    # Stop here rather than export a policy this program would feed the wrong inputs.
    if tuple(meta["joint_names"].split(",")) != contract.MODEL_JOINT_ORDER:
        raise ValueError("joint order differs from contract.MODEL_JOINT_ORDER")
    if not np.allclose([float(v) for v in meta["action_scale"].split(",")], contract.ACTION_SCALE):
        raise ValueError("action scale differs from contract.ACTION_SCALE")
    size = graph.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    if size != contract.OBS_SIZE:
        raise ValueError(f"ONNX takes {size} inputs, contract says {contract.OBS_SIZE}")
    if meta["body_names"].split(",")[0] != "base":
        raise ValueError("the first clip body must be the base")

    model = mujoco.MjModel.from_xml_path(str(MJLAB_SCENE_XML))
    limits = np.array([model.jnt_range[model.joint(name).id] for name in JOINT_ORDER])
    # The ONNX has an unnamed constant for the normalizer's divisor; it is the only other (1, 565).
    std = next(v for k, v in tensors.items() if v.shape == (1, size) and "_mean" not in k)
    layers = {}
    for i, layer in enumerate((0, 2, 4, 6)):
        layers[f"w{i}"] = tensors[f"policy.mlp.{layer}.weight"]
        layers[f"b{i}"] = tensors[f"policy.mlp.{layer}.bias"]
    np.savez_compressed(
        args.out,
        **layers,
        obs_mean=tensors["policy.obs_normalizer._mean"][0],
        obs_std=std[0],
        clip_q=tensors["joint_pos.1"],
        clip_qd=tensors["joint_vel.1"],
        clip_base_quat=tensors["body_quat_w.1"][:, 0],
        joint_lower=limits[:, 0],
        joint_upper=limits[:, 1],
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
