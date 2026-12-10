# Adding 36 rays to simulate a 360-degree LiDAR sensor in MuJoCo. Each ray is represented as a site, and a corresponding rangefinder 
# is created for each site. The rays are evenly spaced around the z-axis, with a length of 0.08 units and a small size for visualization 
# purposes. The output is formatted as XML snippets that can be directly pasted into the appropriate sections of the MuJoCo model file.
"""
import math
n = 36
print("=== SITES (paste inside <body name='body_assembly' ...>) ===\n")
for i in range(n):
    rad = math.radians(i * (360 / n))
    x, y = math.cos(rad), math.sin(rad)
    print(f'<site name="lidar_ray{i}" pos="0 0 0.08" zaxis="{x:.4f} {y:.4f} 0" size="0.005" group="3"/>')

print("\n=== RANGEFINDERS (paste inside <sensor>...</sensor>) ===\n")
for i in range(n):
    print(f'<rangefinder site="lidar_ray{i}" name="lidar_range{i}"/>')"""


# Adding 575 rays to simulate a 360-degree LiDAR sensor in MuJoCo. Each ray is represented as a site, and a corresponding rangefinder
# is created for each site. The rays are evenly spaced around the z-axis, with a length of 0.08 units and a small size for visualization 
# purposes. The output is formatted as XML snippets that can be directly pasted into the appropriate sections of the MuJoCo model file.
import math

# --- Tunable parameters ---
n_azimuth = 36          # horizontal beams per ring (every 10°)
n_elevation = 16        # vertical channels (like a Velodyne VLP-16)
elev_min_deg = -15.0    # bottom beam tilt
elev_max_deg = 15.0     # top beam tilt
mount_z = 0.08          # height of LiDAR above body_assembly origin
# --------------------------

sites = []
sensors = []

idx = 0
for e in range(n_elevation):
    # evenly space elevation angles
    if n_elevation == 1:
        elev_deg = 0.0
    else:
        elev_deg = elev_min_deg + (elev_max_deg - elev_min_deg) * e / (n_elevation - 1)
    elev = math.radians(elev_deg)

    for a in range(n_azimuth):
        azim = math.radians(a * (360.0 / n_azimuth))

        # Beam direction in body frame (this is the +z axis of the site,
        # because rangefinder shoots along site +z)
        x = math.cos(elev) * math.cos(azim)
        y = math.cos(elev) * math.sin(azim)
        z = math.sin(elev)

        sites.append(
            f'<site name="lidar_ray{idx}" pos="0 0 {mount_z}" '
            f'zaxis="{x:.5f} {y:.5f} {z:.5f}" size="0.003" group="3"/>'
        )
        sensors.append(
            f'<rangefinder site="lidar_ray{idx}" name="lidar_range{idx}"/>'
        )
        idx += 1

print(f"=== {idx} SITES (paste inside <body name='body_assembly' ...>) ===\n")
print("\n".join(sites))
print(f"\n=== {idx} RANGEFINDERS (paste inside <sensor>...</sensor>) ===\n")
print("\n".join(sensors))