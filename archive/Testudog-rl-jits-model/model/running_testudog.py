import time
import numpy as np
import mujoco
import mujoco.viewer


model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
# For 3d array:
# --- Pre-compute LiDAR metadata once ---
lidar_sensor_ids = []
lidar_site_ids = []
for i in range(model.nsensor):
    if model.sensor_type[i] == mujoco.mjtSensor.mjSENS_RANGEFINDER:
        lidar_sensor_ids.append(i)
        # The site this rangefinder is attached to:
        site_id = model.sensor_objid[i]
        lidar_site_ids.append(site_id)

lidar_sensor_ids = np.array(lidar_sensor_ids)
lidar_site_ids = np.array(lidar_site_ids)
n_beams = len(lidar_sensor_ids)
print(f"Found {n_beams} LiDAR beams")

# Sensor data addresses (rangefinder is 1 value each, but be safe)
sensor_adr = np.array([model.sensor_adr[i] for i in lidar_sensor_ids])

def get_point_cloud():
    """Return (N, 3) array of world-frame hit points. Misses are dropped."""
    # Distances from each beam (-1 = no hit)
    dists = data.sensordata[sensor_adr]

    # Each site's world-frame position and rotation matrix
    # site_xpos is (nsite, 3), site_xmat is (nsite, 9) row-major 3x3
    origins = data.site_xpos[lidar_site_ids]                    # (N, 3)
    mats = data.site_xmat[lidar_site_ids].reshape(-1, 3, 3)     # (N, 3, 3)

    # Beam direction in world frame is the site's +z axis = 3rd column of rotation
    dirs = mats[:, :, 2]                                        # (N, 3)

    # Compute hit points
    hits = origins + dirs * dists[:, None]                      # (N, 3)

    # Filter out misses
    valid = dists > 0
    return hits[valid], dists[valid]

# --- Run sim ---
with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    last_print = 0
    while viewer.is_running() and time.time() - start < 30:
        step_start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()

        if time.time() - last_print > 1.0:
            points, dists = get_point_cloud()
            print(f"point cloud: {len(points)} hits, "
                  f"closest = {dists.min():.2f} m, "
                  f"furthest = {dists.max():.2f} m")
            last_print = time.time()

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)



# For 2d array:
"""
# Find all rangefinder sensor IDs once
lidar_ids = [
    i for i in range(model.nsensor)
    if model.sensor_type[i] == mujoco.mjtSensor.mjSENS_RANGEFINDER
]
print(f"Found {len(lidar_ids)} LiDAR beams")


with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    last_print = 0
    while viewer.is_running() and time.time() - start < 30:
        step_start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()

        # Print scan once per second
        if time.time() - last_print > 1.0:
            ranges = np.array([data.sensordata[model.sensor_adr[i]] for i in lidar_ids])
            # -1 means "no hit within range"
            ranges[ranges < 0] = np.inf
            print(f"min range: {ranges.min():.2f} m, max: {ranges[np.isfinite(ranges)].max() if np.any(np.isfinite(ranges)) else 0:.2f} m")
            last_print = time.time()

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
"""
