"""UR16e kinematics using driver calibration origins, or nominal DH offline.

The integrated launch supplies the same calibration YAML to planner and driver.
Without a file the historical nominal model remains available for comparison.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from roboticstoolbox import DHRobot, RevoluteDH, ERobot, ET
from spatialmath import SE3
import yaml

from move_robot.ur10e_kinematics import UR10eKinematics


class UR16eKinematics(UR10eKinematics):
    """UR16e geometry with the previously tested numerical IK infrastructure."""

    @staticmethod
    def create_model() -> DHRobot:
        # Standard DH (metres), manufacturer nominal data, NOT physical TCP.
        a = (0.0, -0.4784, -0.3600, 0.0, 0.0, 0.0)
        d = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
        alpha = (math.pi / 2.0, 0.0, 0.0, math.pi / 2.0, -math.pi / 2.0, 0.0)
        robot = DHRobot(
            [
                RevoluteDH(a=ai, d=di, alpha=alphai, qlim=np.array([-limit, limit]))
                for ai, di, alphai, limit in zip(a, d, alpha, UR16E_LIMITS)
            ],
            name="UR16e",
            manufacturer="Universal Robots",
        )
        robot.qz = np.zeros(6, dtype=float)
        robot.qr = np.array((math.pi, 0.0, 0.0, 0.0, math.pi / 2.0, 0.0), dtype=float)
        robot.q = robot.qz.copy()
        return robot

    def __init__(self, calibration_file: str = ""):
        self.calibration_hash = "nominal"
        if not calibration_file:
            super().__init__()
            return
        data = yaml.safe_load(Path(calibration_file).expanduser().read_text())[
            "kinematics"
        ]
        chain = None
        for index, name in enumerate(
            ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
        ):
            origin = data[name]
            values = [float(origin[k]) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Nonfinite UR calibration origin: {name}")
            fixed = SE3(values[:3]) * SE3.RPY(values[3:], order="zyx")
            joint = ET.SE3(fixed) * ET.Rz(jindex=index)
            chain = joint if chain is None else chain * joint
        # The origins are exactly ur_description's joint origins in controller
        # base. Include its wrist_3 -> flange -> tool0 fixed rotations.
        terminal = SE3.RPY([0, -math.pi / 2, -math.pi / 2], order="zyx") * SE3.RPY(
            [math.pi / 2, 0, math.pi / 2], order="zyx"
        )
        self.robot = ERobot(chain * ET.SE3(terminal), name="UR16e calibrated")
        for link, limit in zip(
            (l for l in self.robot.links if l.isjoint), UR16E_LIMITS
        ):
            link.qlim = np.array([-limit, limit])
        self.robot.qz = np.zeros(6)
        self.robot.qr = np.array(
            [math.pi, -math.pi / 2, -math.pi / 2, -math.pi / 2, math.pi / 2, 0.0]
        )
        self.robot.q = self.robot.qz.copy()
        self.calibration_hash = str(data.get("hash", "unidentified"))


UR16E_LIMITS = np.array(
    [2 * math.pi, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi]
)
