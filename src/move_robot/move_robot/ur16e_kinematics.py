"""Nominal UR16e DH kinematics for *offline* AtomSlicer path validation.

Reuse the thesis solver, continuation, joint-wrap optimization and FK gates.
The real robot-specific ``ur16e_calibration.yaml`` used by ur_robot_driver is
more authoritative than these manufacturer's nominal DH values; a calibrated
FK agreement check is required before any trajectory may be executed.

Parameters: https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
AxisForge models/ur16e/DH/UR16e.py independently uses the same values.
"""

from __future__ import annotations

import math

import numpy as np
from roboticstoolbox import DHRobot, RevoluteDH

from move_robot.ur10e_kinematics import UR10eKinematics


class UR16eKinematics(UR10eKinematics):
    """UR16e geometry with the previously tested numerical IK infrastructure."""

    @staticmethod
    def create_model() -> DHRobot:
        # Standard DH (metres), manufacturer nominal data, NOT physical TCP.
        a = (0.0, -0.4784, -0.3600, 0.0, 0.0, 0.0)
        d = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
        alpha = (math.pi / 2.0, 0.0, 0.0,
                 math.pi / 2.0, -math.pi / 2.0, 0.0)
        limits = np.array((-2.0 * math.pi, 2.0 * math.pi), dtype=float)
        robot = DHRobot(
            [RevoluteDH(a=ai, d=di, alpha=alphai, qlim=limits.copy())
             for ai, di, alphai in zip(a, d, alpha)],
            name="UR16e", manufacturer="Universal Robots",
        )
        robot.qz = np.zeros(6, dtype=float)
        robot.qr = np.array((math.pi, 0.0, 0.0, 0.0,
                             math.pi / 2.0, 0.0), dtype=float)
        robot.q = robot.qz.copy()
        return robot
