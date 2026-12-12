"""UR driver plus the single tool/print-frame authority used by the thesis."""

import math
from pathlib import Path
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    LogInfo,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    share = Path(get_package_share_directory("move_robot"))
    cfg = yaml.safe_load(Path(value("config")).expanduser().read_text())
    mode = value("mode")
    calibration = (
        value("calibration_file")
        or cfg["robot"].get("calibration_file")
        or str(share / "config/ur16e_calibration.yaml")
    )
    calibration = str(Path(calibration).expanduser().resolve())
    actions = []
    if value("start_driver").lower() == "true":
        driver = (
            Path(get_package_share_directory("ur_robot_driver"))
            / "launch/ur_control.launch.py"
        )
        driver_arguments = {
            "ur_type": "ur16e",
            "robot_ip": value("robot_ip") or cfg["robot"]["ip"],
            "use_fake_hardware": "true" if mode == "fake" else "false",
            "kinematics_params_file": calibration,
            "initial_joint_controller": (
                "joint_trajectory_controller"
                if mode == "fake"
                else "scaled_joint_trajectory_controller"
            ),
            "launch_rviz": value("rviz"),
            "headless_mode": value("headless_mode"),
        }
        if mode == "fake":
            driver_arguments["description_file"] = str(
                share / "config/ur16e_fake.urdf.xacro"
            )
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(driver)),
                launch_arguments=driver_arguments.items(),
            )
        )
    tool = cfg["tool"]
    if value("publish_frames").lower() == "true":
        bed = cfg["bed"]
        if value("bed_frame_file"):
            bed = yaml.safe_load(Path(value("bed_frame_file")).expanduser().read_text())
            if (
                bed.get("parent_frame") != "base"
                or bed.get("child_frame") != "print_frame"
            ):
                raise ValueError("Bed frame must be base -> print_frame")
        xyz = list(bed["translation_m"])
        quat = bed.get("rotation_xyzw", bed.get("quaternion_xyzw"))
        if (
            len(xyz) != 3
            or not quat
            or len(quat) != 4
            or not all(math.isfinite(x) for x in xyz + quat)
        ):
            raise ValueError("Invalid bed transform")
        norm = math.sqrt(sum(x * x for x in quat))
        if norm < 1e-12:
            raise ValueError("Invalid bed quaternion")
        quat = [x / norm for x in quat]
        qx, qy, qz, qw = quat
        normal = [
            2 * (qx * qz + qy * qw),
            2 * (qy * qz - qx * qw),
            1 - 2 * (qx * qx + qy * qy),
        ]
        lift = float(value("air_print_height_mm")) * 0.001
        if not math.isfinite(lift):
            raise ValueError("Air-print height must be finite")
        xyz = [x + n * lift for x, n in zip(xyz, normal)]
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="print_frame_publisher",
                arguments=[
                    "--x",
                    str(xyz[0]),
                    "--y",
                    str(xyz[1]),
                    "--z",
                    str(xyz[2]),
                    "--qx",
                    str(quat[0]),
                    "--qy",
                    str(quat[1]),
                    "--qz",
                    str(quat[2]),
                    "--qw",
                    str(quat[3]),
                    "--frame-id",
                    "base",
                    "--child-frame-id",
                    "print_frame",
                ],
            )
        )
        offset = [float(x) * 0.001 for x in tool["tip_offset_mm"]]
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="nozzle_tip_publisher",
                arguments=[
                    "--x",
                    str(offset[0]),
                    "--y",
                    str(offset[1]),
                    "--z",
                    str(offset[2]),
                    "--frame-id",
                    "tool0",
                    "--child-frame-id",
                    "nozzle_tip_preview",
                ],
            )
        )
        if not value("bed_frame_file"):
            actions.append(
                LogInfo(
                    msg="Using saved bed placement from config; supply bed_frame_file after probing a changed setup."
                )
            )
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory("move_robot"))
    defaults = dict(
        config=str(share / "config/ur16e_print.yaml"),
        mode="fake",
        robot_ip="",
        calibration_file="",
        start_driver="true",
        rviz="false",
        headless_mode="false",
        publish_frames="true",
        bed_frame_file="",
        air_print_height_mm="30.0",
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                k,
                default_value=v,
                **({"choices": ["fake", "real"]} if k == "mode" else {})
            )
            for k, v in defaults.items()
        ]
        + [OpaqueFunction(function=setup)]
    )
