"""The L2 lidar -> height map pipeline: the robot's version of the training ray-caster
(docs/perception_pipeline.md).

    L2 driver (unilidar_sdk2, ROS 2) -> Point-LIO (lidar-inertial odometry)
      -> ``elevation_map`` (2.5D grid, 5 cm) -> ``sampler`` (29 x 17 scan, yaw-aligned)
      -> ``link`` (UDP on localhost, with the lidar timestamp) -> the control loop's ``MapSource``

Numpy only, like ``onboard``: ``frames``, ``elevation_map``, ``sampler``, ``link``.
ROS 2 only: ``ros_node`` (the perception process). Development only: ``synthetic`` and
``check_synthetic`` (a simulated L2 over a step, a ramp and stairs).
"""
