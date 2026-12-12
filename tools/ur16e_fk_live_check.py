#!/usr/bin/env python3
"""Read-only comparison of nominal and calibrated UR16e FK to synchronized TF.

Uses /joint_states and tf2 base -> tool0 from the running real UR16e driver.
This tool creates NO trajectory publishers and issues NO robot commands.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from collections import deque
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
import tf2_ros

from move_robot.ur10e_kinematics import JOINT_NAMES
from move_robot.ur16e_kinematics import UR16eKinematics


class FKObserver(Node):
    def __init__(self):
        super().__init__("ur16e_fk_live_check")
        self.samples = deque(maxlen=200)
        self.last_q = None
        self.last_joint_received = 0.0
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.sub = self.create_subscription(
            JointState, "/joint_states", self._on_joints, qos_profile_sensor_data
        )

    def _on_joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if not all(name in positions for name in JOINT_NAMES):
            return
        q = np.asarray([positions[name] for name in JOINT_NAMES], dtype=float)
        if np.all(np.isfinite(q)):
            self.last_q = q
            self.last_joint_received = time.monotonic()
            if msg.header.stamp.sec or msg.header.stamp.nanosec:
                self.samples.append(
                    (
                        q.copy(),
                        Time.from_msg(msg.header.stamp),
                        self.last_joint_received,
                    )
                )


def quat_to_rotation(x, y, z, w):
    q = np.asarray((x, y, z, w), dtype=float)
    if not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid TF quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "src/move_robot/config/ur16e_calibration.yaml",
    )
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    nominal = UR16eKinematics()
    calibrated = UR16eKinematics(str(args.calibration_file))
    offset = np.array([-0.06573, 0.00356, 0.09938])
    rclpy.init()
    observer = FKObserver()
    deadline = time.monotonic() + 15.0
    rows = []
    try:
        while time.monotonic() < deadline and len(rows) < args.samples:
            rclpy.spin_once(observer, timeout_sec=0.02)
            if not observer.samples:
                continue
            q, stamp, received = observer.samples[0]
            source_age = (
                observer.get_clock().now().nanoseconds - stamp.nanoseconds
            ) * 1e-9
            if (
                time.monotonic() - received > 0.5
                or source_age > 0.5
                or source_age < -0.1
            ):
                observer.samples.popleft()
                continue
            try:
                # Request TF at exactly the joint timestamp; never compare two
                # independently received latest states during motion.
                transform = observer.tf_buffer.lookup_transform("base", "tool0", stamp)
            except tf2_ros.TransformException:
                continue
            observer.samples.popleft()
            actual = transform.transform
            xyz = np.array(
                [actual.translation.x, actual.translation.y, actual.translation.z]
            )
            rotation = quat_to_rotation(
                actual.rotation.x,
                actual.rotation.y,
                actual.rotation.z,
                actual.rotation.w,
            )
            row = dict(stamp_sec=stamp.nanoseconds * 1e-9)
            for label, model in [("nominal", nominal), ("calibrated", calibrated)]:
                pose = model.robot.fkine(q).A
                row[label + "_position_mm"] = float(
                    1000 * np.linalg.norm(pose[:3, 3] - xyz)
                )
                row[label + "_orientation_deg"] = math.degrees(
                    math.acos(
                        float(
                            np.clip(
                                (np.trace(pose[:3, :3].T @ rotation) - 1) * 0.5, -1, 1
                            )
                        )
                    )
                )
                row[label + "_nozzle_mm"] = float(
                    1000
                    * np.linalg.norm(
                        pose[:3, 3] + pose[:3, :3] @ offset - (xyz + rotation @ offset)
                    )
                )
            row.update({name: float(value) for name, value in zip(JOINT_NAMES, q)})
            rows.append(row)
        if len(rows) != args.samples:
            print(
                f"FAIL: only {len(rows)}/{args.samples} synchronized joint/TF samples received"
            )
            return 1
        print("READ-ONLY base -> tool0 FK comparison at exact joint timestamps")
        print("Calibration:", calibrated.calibration_hash)
        for label in ("nominal", "calibrated"):
            print(
                f'{label}: max position {max(r[label+"_position_mm"] for r in rows):.6f} mm, '
                f'orientation {max(r[label+"_orientation_deg"] for r in rows):.6f} deg, '
                f'nozzle {max(r[label+"_nozzle_mm"] for r in rows):.6f} mm'
            )
        if args.csv:
            with args.csv.expanduser().open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(
            "Repeat at several operator-positioned stationary configurations. "
            "This compares software frames; it does not measure physical nozzle accuracy."
        )
        return 0
    finally:
        observer.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
