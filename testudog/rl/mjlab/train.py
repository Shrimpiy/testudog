"""mjlab's train CLI with the Testudog tasks registered.

    python -m testudog.rl.mjlab.train Testudog-Velocity-Rough-Teacher --env.scene.num-envs 4096

mjlab's own ``mjlab.scripts.train`` only discovers the tasks inside mjlab, so
this imports ``testudog.rl.mjlab.tasks`` first. All of its flags apply
(``--help`` lists them); ``--gpu-ids None`` trains on the CPU.
"""

import testudog.rl.mjlab.tasks  # noqa: F401  (registers the Testudog tasks)
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
