#!/usr/bin/env python3
"""Read-only comparison of nominal UR16e DH FK to live *calibrated* URDF TF.

Uses /joint_states and tf2 base -> tool0 from the running real UR16e driver.
This tool creates NO trajectory publishers and issues NO robot commands.
"""
from __future__ import annotations

import math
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
        super().__init__('ur16e_fk_live_check')
        self.last_q = None
        self.last_joint_received = 0.0
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.sub = self.create_subscription(JointState, '/joint_states',
                                            self._on_joints, qos_profile_sensor_data)

    def _on_joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if not all(name in positions for name in JOINT_NAMES):
            return
        q = np.asarray([positions[name] for name in JOINT_NAMES], dtype=float)
        if np.all(np.isfinite(q)):
            self.last_q = q
            self.last_joint_received = time.monotonic()


def quat_to_rotation(x, y, z, w):
    q = np.asarray((x, y, z, w), dtype=float)
    if not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-12:
        raise ValueError('Invalid TF quaternion')
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def main():
    rclpy.init()
    observer = FKObserver()
    deadline = time.monotonic() + 12.0
    try:
        transform = None
        while time.monotonic() < deadline:
            rclpy.spin_once(observer, timeout_sec=0.1)
            if observer.last_q is None or time.monotonic() - observer.last_joint_received > 0.25:
                continue
            try:
                transform = observer.tf_buffer.lookup_transform('base', 'tool0', Time())
                break
            except tf2_ros.TransformException:
                continue
        if transform is None:
            print('FAIL: fresh /joint_states or base->tool0 TF missing; no comparison')
            return 1
        actual = transform.transform
        actual_xyz = np.array([actual.translation.x, actual.translation.y,
                               actual.translation.z], dtype=float)
        actual_rot = quat_to_rotation(actual.rotation.x, actual.rotation.y,
                                      actual.rotation.z, actual.rotation.w)
        nominal = np.asarray(UR16eKinematics().robot.fkine(observer.last_q).A,
                             dtype=float)
        position_mm = 1000.0 * np.linalg.norm(nominal[:3, 3] - actual_xyz)
        relative = nominal[:3, :3].T @ actual_rot
        orientation_deg = math.degrees(math.acos(
            np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)))
        print('READ-ONLY UR16e FK comparison, same robot state (no robot command)')
        print('Joint order:', ', '.join(JOINT_NAMES))
        print('Joint positions [rad]:', np.round(observer.last_q, 6).tolist())
        print('Calibrated base->tool0 TF position [m]:', actual_xyz.tolist())
        print('Nominal DH predicted position [m]:', nominal[:3, 3].tolist())
        print(f'Position discrepancy: {position_mm:.3f} mm')
        print(f'Orientation discrepancy: {orientation_deg:.4f} deg')
        print('Test at multiple safe configurations under lab procedures; '
              'any significant discrepancy requires calibrated IK before motion.')
        return 0
    finally:
        observer.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
