import time

import mujoco
import mujoco.viewer

# Load your scene, which includes Robot-1.xml
model = mujoco.MjModel.from_xml_path("Scene-1.xml")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Run for 30 seconds
    start = time.time()
    while viewer.is_running() and time.time() - start < 30:
        step_start = time.time()

        mujoco.mj_step(model, data)

        viewer.sync()

        # Keep real-time-ish
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
