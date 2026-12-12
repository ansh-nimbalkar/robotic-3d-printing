"""Bring up the UR16e and open the original AxisForge keyboard probe exclusively."""

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    ExecuteProcess,
    LogInfo,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
import yaml


def setup(context):
    def get(name):
        return LaunchConfiguration(name).perform(context)

    share = Path(get_package_share_directory("move_robot"))
    cfg = yaml.safe_load(Path(get("config")).expanduser().read_text())
    calibration = (
        get("calibration_file")
        or cfg["robot"].get("calibration_file")
        or str(share / "config/ur16e_calibration.yaml")
    )
    arguments = {k: get(k) for k in ("config", "mode", "robot_ip", "start_driver")}
    arguments.update(calibration_file=calibration, publish_frames="false")
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / "launch/ur16e_robot.launch.py")),
            launch_arguments=arguments.items(),
        )
    ]
    cmd = [
        "ros2",
        "run",
        "print_control",
        "bed_probe",
        "--config",
        get("probe_config"),
        "--output",
        get("output"),
        "--paper-mm",
        get("paper_mm"),
    ]
    if get("mode") != "real":
        cmd.append("--dry-run")
    if get("open_terminal").lower() == "true":
        actions.append(
            ExecuteProcess(
                cmd=["xterm", "-hold", "-e", *cmd],
                additional_env={"AXISFORGE_KINEMATICS_FILE": calibration},
                output="screen",
            )
        )
    else:
        actions.append(
            LogInfo(
                msg="Run in a second sourced terminal: AXISFORGE_KINEMATICS_FILE="
                + calibration
                + " "
                + " ".join(cmd)
            )
        )
    actions.append(
        LogInfo(
            msg="Probe session: move_ur, AtomSlicer planning and motor follower are intentionally absent."
        )
    )
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory("move_robot"))
    defaults = dict(
        config=str(share / "config/ur16e_print.yaml"),
        mode="fake",
        robot_ip="",
        start_driver="true",
        calibration_file="",
        probe_config=str(share / "config/axisforge_probe.yaml"),
        output=str(Path.home() / ".ros/atomslicer/bed_contacts.yaml"),
        paper_mm=".1",
        open_terminal="false",
    )
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
        + [OpaqueFunction(function=setup)]
    )
