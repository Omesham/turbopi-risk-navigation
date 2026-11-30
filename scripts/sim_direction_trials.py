import csv
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock

OUTPUT = Path.home() / "turbopi-risk-navigation/data/sim_direction_trials.csv"
SPEED = 0.2
DURATION = 1.5
REPEATS = 3

DIRECTIONS = {
    "forward": (1.0, 0.0),
    "left": (0.0, 1.0),
    "forward_left": (1 / math.sqrt(2), 1 / math.sqrt(2)),
}

class Experiment(Node):
    def __init__(self):
        super().__init__("direction_experiment")
        self.sim_time = None
        self.position = None
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)

    def on_clock(self, msg):
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def on_odom(self, msg):
        p = msg.pose.pose.position
        self.position = (p.x, p.y)

    def send(self, vx=0.0, vy=0.0):
        msg = TwistStamped()
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        self.publisher.publish(msg)

    def run_for(self, duration, vx=0.0, vy=0.0):
        start = self.sim_time
        deadline = time.monotonic() + 30

        while self.sim_time - start < duration:
            if time.monotonic() > deadline:
                raise TimeoutError("Gazebo clock stalled or simulation is too slow.")
            self.send(vx, vy)
            rclpy.spin_once(self, timeout_sec=0.05)

        self.stop()
        return self.sim_time - start

    def stop(self):
        for _ in range(5):
            self.send()
            rclpy.spin_once(self, timeout_sec=0.05)

rclpy.init()
node = Experiment()
rows = []

try:
    print("Waiting for Gazebo...")
    deadline = time.monotonic() + 15

    while node.sim_time is None or node.position is None:
        if time.monotonic() > deadline:
            raise TimeoutError("No Gazebo clock or odometry received.")
        rclpy.spin_once(node, timeout_sec=0.1)

    for direction, (ux, uy) in DIRECTIONS.items():
        for trial in range(1, REPEATS + 1):
            print(f"\nTesting {direction}, trial {trial}/{REPEATS}")

            node.run_for(0.3)
            start_pos = node.position
            vx, vy = SPEED * ux, SPEED * uy

            elapsed = node.run_for(DURATION, vx, vy)
            node.run_for(0.2)
            end_pos = node.position

            dx = end_pos[0] - start_pos[0]
            dy = end_pos[1] - start_pos[1]

            actual_forward = dx * ux + dy * uy
            sideways_error = -dx * uy + dy * ux
            expected = SPEED * elapsed
            error = actual_forward - expected

            rows.append({
                "direction": direction,
                "trial": trial,
                "sim_seconds": round(elapsed, 4),
                "expected_cm": round(expected * 100, 3),
                "actual_cm": round(actual_forward * 100, 3),
                "error_cm": round(error * 100, 3),
                "sideways_error_cm": round(sideways_error * 100, 3),
            })

            print(f"Expected: {expected * 100:.2f} cm")
            print(f"Actual:   {actual_forward * 100:.2f} cm")
            print(f"Error:    {error * 100:+.2f} cm")

            # Return toward the starting position before the next trial.
            node.run_for(elapsed, -vx, -vy)
            node.run_for(0.3)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n========== SUMMARY ==========")
    for direction in DIRECTIONS:
        values = [r["error_cm"] for r in rows if r["direction"] == direction]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
        print(f"{direction}: mean error {mean:+.2f} cm, SD {sd:.2f} cm")

    print(f"\nSaved {len(rows)} trials to {OUTPUT}")

except (TimeoutError, RuntimeError, OSError) as exc:
    node.get_logger().error(f"Experiment failed: {exc}")
    raise

finally:
    node.stop()
    node.destroy_node()
    rclpy.shutdown()
