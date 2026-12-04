"""Live LiDAR/depth sensor fusion and sampled mecanum collision-risk planning."""

import json
import logging
import math
import struct
import time
from pathlib import Path

from obstacle_geometry import (LidarView, LocalMap, Surface, build_lidar_surfaces,
                               path_is_observed, sampled_collision_risk)

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan, PointCloud2
from tf2_ros import Buffer, TransformListener

LOGGER = logging.getLogger("sensor_risk")
MODEL_PATH = Path.home() / "turbopi-risk-navigation/models/mecanum_uncertainty_sim.json"
BASE_FRAME = "turbopi/base_link"
SPEED = 0.20
REFERENCE_DURATION = 0.8
STEP_DURATION = 0.8
MAX_RISK = 0.05
STALE_SECONDS = 2.0
MAX_STEP_WALL_SECONDS = 30.0
ROBOT_RADIUS = math.hypot(0.187 / 2, 0.162 / 2)
SAFETY_MARGIN = 0.13
COLLISION_RADIUS = ROBOT_RADIUS + SAFETY_MARGIN
DEPTH_SPACING_PX = 16
DEPTH_VOXEL = 0.10
MAX_DEPTH_POINTS = 500
MAX_MAP_DISTANCE = 2.5

DIRECTIONS = {
    "forward": (1.0, 0.0),
    "forward_left": (1 / math.sqrt(2), 1 / math.sqrt(2)),
    "forward_right": (1 / math.sqrt(2), -1 / math.sqrt(2)),
    "left": (0.0, 1.0),
    "right": (0.0, -1.0),
    "backward_left": (-1 / math.sqrt(2), 1 / math.sqrt(2)),
    "backward_right": (-1 / math.sqrt(2), -1 / math.sqrt(2)),
    "backward": (-1.0, 0.0),
}


def load_model():
    """Validate the calibrated X/Y error distribution for supported motions."""
    with MODEL_PATH.open(encoding="utf-8") as stream:
        model = json.load(stream)
    motions = model["motions"]
    for direction in DIRECTIONS:
        data = motions[direction]
        mean, covariance = data["mean_error"], data["covariance"]
        values = [float(mean["x_error_cm"]), float(mean["y_error_cm"]), *(float(covariance[i][j]) for i in range(2) for j in range(2))]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite motion uncertainty: {direction}")
        xx, xy, yx, yy = values[2:]
        if xx < 0 or yy < 0 or abs(xy - yx) > 1e-7 or xy * xy > xx * yy + 1e-8:
            raise ValueError(f"Invalid covariance matrix: {direction}")
    return model


def quaternion_rotate(x, y, z, q):
    """Rotate an XYZ vector by a ROS quaternion, without extra dependencies."""
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    tx, ty, tz = 2 * (qy * z - qz * y), 2 * (qz * x - qx * z), 2 * (qx * y - qy * x)
    return (x + qw * tx + qy * tz - qz * ty,
            y + qw * ty + qz * tx - qx * tz,
            z + qw * tz + qx * ty - qy * tx)


def transform_point(x, y, z, tf):
    """Express a sensor measurement in the robot-base coordinate frame."""
    rx, ry, rz = quaternion_rotate(x, y, z, tf.transform.rotation)
    t = tf.transform.translation
    return rx + t.x, ry + t.y, rz + t.z


def collision_risk(obstacles, direction, model, duration):
    """Estimate collision probability from correlated mecanum motion errors."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Unsupported movement: {direction}")
    return sampled_collision_risk(obstacles, DIRECTIONS[direction], model["motions"][direction],
                                  duration, SPEED, REFERENCE_DURATION, COLLISION_RADIUS)


def motion_assessment(obstacles, direction, model, duration):
    """Return sampled collision risk and whether LiDAR observed the swept lane."""
    risk = collision_risk(obstacles, direction, model, duration)
    view = obstacles.lidar if isinstance(obstacles, LocalMap) else None
    visible = path_is_observed(view, DIRECTIONS[direction], SPEED * duration, COLLISION_RADIUS, MAX_MAP_DISTANCE)
    return risk, visible


class SensorNavigator(Node):
    """Receive fused obstacle measurements and command the simulated mecanum robot."""

    def __init__(self):
        super().__init__("turbopi_sensor_risk_navigation")
        self.position = None
        self.heading = None
        self.sim_time = None
        self.odom_at = None
        self.clock_at = None
        self.scan_at = None
        self.depth_at = None
        self.scan_points = []
        self.depth_points = []
        self.scan_surfaces = ()
        self.depth_surfaces = ()
        self.lidar_view = None
        self.scan_frame = None
        self.depth_frame = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/laser/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/depth_camera/points", self.on_depth, qos_profile_sensor_data)
        self._last_tf_warning = 0.0

    def on_odom(self, msg):
        """Update measured position and heading."""
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.position = (p.x, p.y)
        self.heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom_at = time.monotonic()

    def on_clock(self, msg):
        """Update the simulation time and its arrival time."""
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9
        self.clock_at = time.monotonic()

    def sensor_transform(self, frame):
        """Fetch the published calibration from the robot's TF tree."""
        if not frame:
            return None
        try:
            return self.tf_buffer.lookup_transform(BASE_FRAME, frame, Time(), timeout=Duration(seconds=0.0))
        except Exception as exc:
            if time.monotonic() - self._last_tf_warning > 5.0:
                LOGGER.warning("Missing sensor TF %s -> %s: %s", frame, BASE_FRAME, exc)
                self._last_tf_warning = time.monotonic()
            return None

    def on_scan(self, msg):
        """Preserve all LiDAR beams and reconstruct only continuous hit surfaces."""
        tf = self.sensor_transform(msg.header.frame_id)
        if tf is None:
            return
        q = tf.transform.rotation
        sensor_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        t = tf.transform.translation
        ranges = tuple(float(r) for r in msg.ranges)
        if len(ranges) < 2 or msg.angle_increment <= 0 or msg.range_max <= msg.range_min:
            LOGGER.warning("Invalid LiDAR scan metadata; ignoring scan")
            return
        view = LidarView((t.x, t.y), sensor_yaw, float(msg.angle_min), float(msg.angle_increment),
                         float(msg.range_min), float(msg.range_max), ranges)
        self.scan_surfaces, hits = build_lidar_surfaces(view, MAX_MAP_DISTANCE)
        self.scan_points = list(hits)
        self.lidar_view = view
        self.scan_at = time.monotonic()
        self.scan_frame = msg.header.frame_id

    def on_depth(self, msg):
        """Fuse XYZ point cells and join neighboring measured depth pixels.

        Only adjacent pixels with nearby XY positions are connected. Missing
        pixels do not become synthetic obstacle surfaces or free-space claims.
        """
        tf = self.sensor_transform(msg.header.frame_id)
        if tf is None:
            return
        fields = {field.name: field for field in msg.fields}
        if any(name not in fields or fields[name].datatype != 7 for name in ("x", "y", "z")):
            LOGGER.warning("Depth PointCloud2 has no FLOAT32 XYZ fields")
            return
        unpack = struct.Struct((">" if msg.is_bigendian else "<") + "f")
        points = {}
        grid = {}
        surfaces = []
        # Adjacent pixel samples are connected only when physically close.
        for row in range(0, msg.height, DEPTH_SPACING_PX):
            for column in range(0, msg.width, DEPTH_SPACING_PX):
                offset = row * msg.row_step + column * msg.point_step
                if offset + msg.point_step > len(msg.data):
                    continue
                x, y, z = (unpack.unpack_from(msg.data, offset + fields[name].offset)[0] for name in ("x", "y", "z"))
                if not all(math.isfinite(v) for v in (x, y, z)):
                    continue
                bx, by, bz = transform_point(x, y, z, tf)
                if not (0.05 <= bz <= 1.2 and math.hypot(bx, by) <= MAX_MAP_DISTANCE):
                    continue
                p = (bx, by)
                grid[(row, column)] = p
                points[(round(bx / DEPTH_VOXEL), round(by / DEPTH_VOXEL))] = p
                # Depth cell size accounts for sparse pixel sampling.
                surfaces.append(Surface(p, p, DEPTH_VOXEL * math.sqrt(2) / 2))
                for neighbor in ((row - DEPTH_SPACING_PX, column), (row, column - DEPTH_SPACING_PX)):
                    q = grid.get(neighbor)
                    if q is not None and math.dist(p, q) <= 0.18:
                        surfaces.append(Surface(q, p, DEPTH_VOXEL / 2))
                if len(grid) >= MAX_DEPTH_POINTS:
                    break
            if len(grid) >= MAX_DEPTH_POINTS:
                break
        self.depth_points = list(points.values())
        self.depth_surfaces = tuple(surfaces)
        self.depth_at = time.monotonic()
        self.depth_frame = msg.header.frame_id

    def check_state(self):
        """Fail closed on missing telemetry, sensor transforms, or stale messages."""
        now = time.monotonic()
        feeds = {"odometry": self.odom_at, "clock": self.clock_at, "LiDAR": self.scan_at, "depth camera": self.depth_at}
        for name, received_at in feeds.items():
            if received_at is None or now - received_at > STALE_SECONDS:
                raise TimeoutError(f"{name} missing/stale for more than {STALE_SECONDS:.1f} s")
        if not all(math.isfinite(v) for v in (*self.position, self.heading, self.sim_time)):
            raise ValueError("Non-finite odometry or simulation clock")
        if abs(self.heading) > math.radians(20):
            raise RuntimeError("Unexpected rotation beyond 20 degrees; stopping")

    def obstacles(self):
        """Return observed LiDAR/depth surfaces with original LiDAR coverage."""
        return LocalMap(tuple(self.scan_surfaces) + tuple(self.depth_surfaces), self.lidar_view)

    def send_velocity(self, direction=None):
        """Publish a robot-frame TwistStamped; None means stop."""
        msg = TwistStamped()
        if direction is not None:
            ux, uy = DIRECTIONS[direction]
            msg.twist.linear.x, msg.twist.linear.y = SPEED * ux, SPEED * uy
        self.publisher.publish(msg)

    def stop(self):
        """Repeatedly command zero velocity during clean shutdown or safety stop."""
        for _ in range(5):
            self.send_velocity()
            rclpy.spin_once(self, timeout_sec=0.05)


def choose_direction(node, model, goal):
    """Rank only measured movements whose estimated collision risk is <= 5%."""
    node.check_state()
    obstacles = node.obstacles()
    gx, gy = goal[0] - node.position[0], goal[1] - node.position[1]
    cos_h, sin_h = math.cos(node.heading), math.sin(node.heading)
    target = (gx * cos_h + gy * sin_h, -gx * sin_h + gy * cos_h)
    current_distance = math.hypot(*target)
    viable = []
    for name, (ux, uy) in DIRECTIONS.items():
        risk, observed = motion_assessment(obstacles, name, model, STEP_DURATION)
        endpoint = (SPEED * STEP_DURATION * ux, SPEED * STEP_DURATION * uy)
        future_distance = math.dist(target, endpoint)
        progress = current_distance - future_distance
        accepted = observed and risk <= MAX_RISK
        if accepted:
            rank = future_distance + (0.08 if ux < 0 else 0.0) + (0.03 if ux == 0 else 0.0) + 0.02 * risk
            viable.append((rank, name))
        state = "SAFE" if accepted else "UNOBSERVED/BLOCKED" if not observed else "RISK REJECTED"
        LOGGER.info("%s: collision risk %.1f%% | goal progress %.1f cm | %s", name, 100 * risk, 100 * progress, state)
    if not viable:
        return None
    viable.sort()
    return viable[0][1]
