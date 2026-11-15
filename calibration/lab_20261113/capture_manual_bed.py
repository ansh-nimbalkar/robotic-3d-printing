#!/usr/bin/env python3
"""Read-only, resumable UR16e nine-point paper-contact recorder."""

from datetime import datetime
from pathlib import Path
import hashlib
import math
import sys
import time

import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from legacy_print_frame import read_annotated_bounds

# --------------------------------------------------
# Laboratory configuration
# --------------------------------------------------

OUTPUT = (
    ROOT / "calibration/lab_20261113/manual_bed_contacts.yaml"
)

GCODE = (
    ROOT / "src/move_robot/gcode/hemisphere_atomslicer.gcode"
)

BED_MM = 235.0
PAPER_MM = 0.10

CALIB_HASH = "calib_912036121568766846"

# Previously measured approximate bed centre in robot base.
CENTRE_BASE_XY = (-613.468127, -253.070530)

# Physical grid coordinates, not robot-base coordinates.
GRID = [
    (30.0, 30.0),
    (117.5, 30.0),
    (205.0, 30.0),
    (205.0, 117.5),
    (117.5, 117.5),
    (30.0, 117.5),
    (30.0, 205.0),
    (117.5, 205.0),
    (205.0, 205.0),
]

JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def save_atomic(doc):
    """Save measurements without losing previous points."""
    doc["stamp"] = datetime.now().astimezone().isoformat()

    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp")
    temporary.write_text(yaml.safe_dump(doc, sort_keys=False))
    temporary.replace(OUTPUT)


def main():

    if not sys.stdin.isatty():
        raise SystemExit(
            "Run the saved Python file in an interactive terminal."
        )

    # The same raw G-code centre used by AtomSlicer.
    raw_centre, pose_count = read_annotated_bounds(GCODE)

    if pose_count != 16077:
        raise SystemExit(
            f"Unexpected annotated G-code: {pose_count} poses"
        )

    checksum = hashlib.sha256(GCODE.read_bytes()).hexdigest()

    # Map the model's raw G-code centre to the physical
    # centre of the 235 x 235 mm plate.
    shift_x = raw_centre[0] - BED_MM / 2.0
    shift_y = raw_centre[1] - BED_MM / 2.0

    # --------------------------------------------------
    # Create or resume measurement session
    # --------------------------------------------------

    if OUTPUT.exists():

        doc = yaml.safe_load(OUTPUT.read_text())

        if (
            not isinstance(doc, dict)
            or doc.get("gcode_sha256") != checksum
        ):
            raise SystemExit(
                "Existing measurement file has different or "
                "unknown G-code. Preserve it and use another filename."
            )

        if (
            doc.get("robot_calibration_hash") != CALIB_HASH
            or doc.get("paper_thickness_mm") != PAPER_MM
        ):
            raise SystemExit(
                "Existing file uses different calibration "
                "or paper thickness."
            )

        records = doc.get("points")

        if not isinstance(records, list) or len(records) > 9:
            raise SystemExit("Invalid existing measurements")

        for i, record in enumerate(records):
            if (
                record.get("point") != i + 1
                or [float(v) for v in record.get("grid_xy", [])]
                != list(GRID[i])
            ):
                raise SystemExit(
                    "Existing records do not match the grid."
                )

        if (
            doc.get("measurement_approved")
            or doc.get("nozzle_tip_verified")
        ):
            raise SystemExit(
                "This file is already approved; refusing to modify it."
            )

        print(
            f"\nRESUMING: {len(records)}/9 points already recorded"
        )

    else:

        doc = {
            "description": (
                "Manual UR16e paper-contact nozzle-tip measurements"
            ),
            "stamp": datetime.now().astimezone().isoformat(),
            "robot_type": "ur16e",
            "reference_frame": "base",
            "robot_calibration_hash": CALIB_HASH,
            "gcode_sha256": checksum,
            "paper_thickness_mm": PAPER_MM,
            "nozzle_tip_verified": False,
            "measurement_approved": False,
            "tcp_offset_mm": [-65.73, 3.56, 99.38],
            "nozzle_rpy_deg": [180.0, 0.0, 90.0],
            "transform": {
                "origin_at_center": True,
                "bed_size_mm": [BED_MM, BED_MM],
                "x_offset": CENTRE_BASE_XY[0] - BED_MM,
                "y_offset": CENTRE_BASE_XY[1] - BED_MM,
                "z_offset": 98.772552,
            },
            "points": [],
        }

        print("\nNEW nine-point measurement session")

    # --------------------------------------------------
    # ROS setup — subscriptions only
    # --------------------------------------------------

    rclpy.init()

    node = Node("manual_bed_contact_capture")

    tf_buffer = Buffer()
    listener = TransformListener(tf_buffer, node)

    state = {
        "msg": None,
        "receipt": 0.0,
    }

    def on_joints(msg):
        if all(name in msg.name for name in JOINTS):
            state["msg"] = msg
            state["receipt"] = time.monotonic()

    subscription = node.create_subscription(
        JointState,
        "/joint_states",
        on_joints,
        qos_profile_sensor_data,
    )

    def sample_stationary_tip():
        """Read five fresh, stationary nozzle-tip samples."""

        samples = []
        deadline = time.monotonic() + 4.0
        last_taken = 0.0
        last_joint_msg = None

        while (
            time.monotonic() < deadline
            and len(samples) < 5
        ):

            rclpy.spin_once(node, timeout_sec=0.06)

            msg = state["msg"]
            now = time.monotonic()

            if (
                msg is None
                or now - state["receipt"] > 0.5
            ):
                continue

            velocities = dict(zip(msg.name, msg.velocity))

            if not all(name in velocities for name in JOINTS):
                continue

            if any(
                abs(velocities[name]) > 0.01
                for name in JOINTS
            ):
                raise RuntimeError(
                    "Robot is still moving. Stop and retry."
                )

            if now - last_taken < 0.12:
                continue

            try:
                tf = tf_buffer.lookup_transform(
                    "base",
                    "nozzle_tip_preview",
                    Time(),
                )
            except Exception:
                continue

            stamp_ns = (
                tf.header.stamp.sec * 10**9
                + tf.header.stamp.nanosec
            )

            age = (
                node.get_clock().now().nanoseconds - stamp_ns
            ) / 1e9

            if not (-0.2 <= age <= 0.75):
                continue

            pos = tf.transform.translation

            samples.append((
                pos.x * 1000.0,
                pos.y * 1000.0,
                pos.z * 1000.0,
            ))

            last_joint_msg = msg
            last_taken = now

        if len(samples) < 5 or last_joint_msg is None:
            raise RuntimeError(
                "No fresh stationary joint-state/TF samples. "
                "Check real driver and nozzle-tip TF."
            )

        mean = tuple(
            sum(p[i] for p in samples) / len(samples)
            for i in range(3)
        )

        spread = max(
            math.dist(p, mean)
            for p in samples
        )

        if spread > 0.20:
            raise RuntimeError(
                f"Nozzle position varied by {spread:.3f} mm. "
                "Wait for the robot to settle."
            )

        joint_positions = dict(zip(
            last_joint_msg.name,
            last_joint_msg.position,
        ))

        joints = [
            float(joint_positions[name])
            for name in JOINTS
        ]

        return mean, spread, joints

    # --------------------------------------------------
    # Interactive measurement sequence
    # --------------------------------------------------

    print("\n========================================")
    print("UR16e MANUAL NINE-POINT BED PROBE")
    print("========================================")
    print("Robot commands: NONE")
    print("Bed size: 235 x 235 mm")
    print("Paper thickness:", PAPER_MM, "mm")
    print("Measurements use base -> nozzle_tip_preview")
    print()
    print("Use the teach pendant for all robot movements.")
    print("Press ENTER only after achieving paper contact.")
    print("Press q to quit without losing saved measurements.")

    try:

        for index in range(
            len(doc["points"]),
            len(GRID),
        ):

            gx, gy = GRID[index]

            gcode_xy = [
                gx + shift_x,
                gy + shift_y,
            ]

            print("\n========================================")
            print(f"POINT {index + 1}/9")
            print("========================================")

            print(
                f"Physical bed-grid XY: "
                f"({gx:.1f}, {gy:.1f}) mm"
            )

            if index == 4:
                print(
                    "Approximate bed centre in base:",
                    CENTRE_BASE_XY,
                )

            while True:

                answer = input(
                    "\nAt light paper contact and stationary? "
                    "[ENTER=capture, q=quit]: "
                ).strip().lower()

                if answer == "q":
                    print(
                        "Stopped. Previous measurements preserved."
                    )
                    return

                if answer:
                    print("Press ENTER or q.")
                    continue

                try:
                    (x, y, z), spread, joints = (
                        sample_stationary_tip()
                    )
                except RuntimeError as exc:
                    print("RETRY:", exc)
                    continue

                bed_z = z - PAPER_MM

                print("\nMeasured nozzle-tip position:")
                print(f"  X: {x:+.4f} mm")
                print(f"  Y: {y:+.4f} mm")
                print(f"  Z: {z:+.4f} mm")
                print(
                    f"  Bed surface Z: {bed_z:+.4f} mm"
                )
                print(
                    f"  Sample variation: {spread:.4f} mm"
                )

                if index == 4:

                    centre_error = math.hypot(
                        x - CENTRE_BASE_XY[0],
                        y - CENTRE_BASE_XY[1],
                    )

                    print(
                        "Distance from initial centre:",
                        f"{centre_error:.3f} mm",
                    )

                    if centre_error > 5.0:
                        print(
                            "WARNING: Centre differs by >5 mm. "
                            "Inspect the physical grid marking."
                        )

                confirm = input(
                    "\nSave this measurement? [y/N]: "
                ).strip().lower()

                if confirm != "y":
                    print(
                        "NOT SAVED. Adjust position and retry."
                    )
                    continue

                record = {
                    "point": index + 1,
                    "grid_xy": [gx, gy],
                    "gcode_xy": [
                        round(v, 6) for v in gcode_xy
                    ],
                    "nozzle_base_mm": [
                        round(v, 5)
                        for v in (x, y, z)
                    ],
                    "bed_z_mm": round(bed_z, 5),
                    "joints_rad": [
                        round(v, 7) for v in joints
                    ],
                    "stamp": (
                        datetime.now()
                        .astimezone()
                        .isoformat()
                    ),
                }

                doc["points"].append(record)
                save_atomic(doc)

                print(
                    f"\nSAVED POINT {index + 1}/9"
                )
                print("File:", OUTPUT)

                if index < 8:
                    print(
                        "\nRETRACT the nozzle safely using "
                        "the pendant before moving laterally."
                    )

                break

        print("\n========================================")
        print("ALL NINE MEASUREMENTS COMPLETE")
        print("========================================")
        print("Saved:", OUTPUT)
        print("Approval flags remain FALSE")
        print("Retract the nozzle before frame analysis.")

    except (KeyboardInterrupt, EOFError):
        print(
            "\nCapture interrupted. "
            "All previously saved points are preserved."
        )

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
