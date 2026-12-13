"""The perception process: Point-LIO's output -> elevation map -> 29 x 17 scan -> control loop.

Runs on the robot beside the L2 driver and Point-LIO (docs/perception_pipeline.md):

    ros2 launch unitree_lidar_ros2 launch.py          # L2 -> /unilidar/cloud, /unilidar/imu
    ros2 launch point_lio mapping_unilidar_l2.launch.py   # a ROS 2 port of point_lio_unilidar
    python -m testudog.perception.ros_node

Point-LIO publishes, per lidar frame, the registered cloud (world frame, gravity-aligned)
and the pose of the L2's IMU in that world. Each cloud goes into the map; at 50 Hz the scan
is sampled at the newest pose and sent to the control loop with the cloud's time.

Untested: written without ROS 2 or the robot. Topic names differ between Point-LIO ports;
check them with ``ros2 topic list`` and pass them as parameters.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from testudog.perception.elevation_map import ElevationMap
from testudog.perception.frames import L2_IMU_IN_LIDAR, Pose, base_from_odometry, imu_in_base, quat_to_matrix
from testudog.perception.link import PORT, UdpMapSender
from testudog.perception.sampler import sample

STAND_BASE_HEIGHT_M = 0.337  # base over flat ground, standing (check_synthetic.BASE_HEIGHT)


def _stamp(msg) -> float:
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


def _pose(msg: Odometry) -> Pose:
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    return Pose(quat_to_matrix([q.w, q.x, q.y, q.z]), np.array([p.x, p.y, p.z]))


class HeightMapNode(Node):
    def __init__(self):
        super().__init__("testudog_height_map")
        cloud_topic = self.declare_parameter("cloud_topic", "/cloud_registered").value
        odom_topic = self.declare_parameter("odom_topic", "/aft_mapped_to_init").value
        rate = self.declare_parameter("rate_hz", 50.0).value
        port = self.declare_parameter("port", PORT).value
        self.base_from_imu = imu_in_base()
        self.lidar_in_imu = Pose(np.eye(3), -L2_IMU_IN_LIDAR)  # axes parallel (unilidar_sdk2)
        self.map = ElevationMap()
        self.sender = UdpMapSender(port=port)
        self.world_from_imu: Pose | None = None
        self.cloud_time: float | None = None  # monotonic time of the newest cloud in the map
        self.create_subscription(Odometry, odom_topic, self.on_odom, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, cloud_topic, self.on_cloud, qos_profile_sensor_data)
        self.create_timer(1.0 / rate, self.on_timer)
        self.get_logger().info(f"map from {cloud_topic} + {odom_topic}, scan to 127.0.0.1:{port} at {rate:.0f} Hz")

    def to_monotonic(self, stamp: float) -> float:
        """ROS stamps are wall-clock; the control loop's map age uses time.monotonic()."""
        return stamp - (time.time() - time.monotonic())

    def on_odom(self, msg: Odometry) -> None:
        first = self.world_from_imu is None
        self.world_from_imu = _pose(msg)
        if first:  # standing still at start-up: the ground under the body is known
            self.map.seed_ground(base_from_odometry(self.world_from_imu, self.base_from_imu), STAND_BASE_HEIGHT_M)

    def on_cloud(self, msg: PointCloud2) -> None:
        if self.world_from_imu is None:
            return
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(float)
        base = base_from_odometry(self.world_from_imu, self.base_from_imu)
        origin = self.world_from_imu.compose(self.lidar_in_imu).position
        stamp = self.to_monotonic(_stamp(msg))
        self.map.integrate(pts, origin, base, stamp)
        self.cloud_time = stamp

    def on_timer(self) -> None:
        if self.world_from_imu is None or self.cloud_time is None:
            return
        base = base_from_odometry(self.world_from_imu, self.base_from_imu)
        got = sample(self.map, base)
        self.sender.send(got.scan, self.cloud_time, got.coverage)


def main() -> None:
    rclpy.init()
    node = HeightMapNode()
    try:
        rclpy.spin(node)
    finally:
        node.sender.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
