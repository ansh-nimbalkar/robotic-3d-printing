"""One command for driver, frame, planner, executor and optional motor follower."""

import math
from datetime import datetime
from pathlib import Path
import yaml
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
from launch_ros.actions import Node
from move_robot.run_directory import prepare_run_directory


def setup(context):
    def get(name):
        return LaunchConfiguration(name).perform(context)

    def flag(name):
        return get(name).lower() == "true"

    share = Path(get_package_share_directory("move_robot"))
    cfg = yaml.safe_load(Path(get("config")).expanduser().read_text())
    mode, execute, motor = get("mode"), flag("execute"), flag("extrude")
    if motor and (mode != "real" or not execute):
        raise ValueError("extrude=true requires mode=real and execute=true")
    calibration = (
        get("calibration_file")
        or cfg["robot"].get("calibration_file")
        or str(share / "config/ur16e_calibration.yaml")
    )
    air = get("air_print_height_mm") or ("0.0" if motor else "30.0")
    output = prepare_run_directory(get("output_dir"))
    prefix = str(output / "extrusion")
    tool = cfg["tool"]
    r, p, y = [math.radians(x) for x in tool["tcp_to_tool_rpy_deg"]]
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    rotation = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    # IK expects the process-TCP-to-tool0 transform. Rotate and invert the
    # physical tool0-to-tip translation into that process frame.
    offset = [
        -sum(row[i] * tool["tip_offset_mm"][i] * 0.001 for i in range(3))
        for row in rotation
    ]
    controller = (
        "scaled_joint_trajectory_controller"
        if mode == "real"
        else "joint_trajectory_controller"
    )
    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share / "launch/ur16e_robot.launch.py")),
        launch_arguments=(
            {
                k: get(k)
                for k in (
                    "config",
                    "mode",
                    "robot_ip",
                    "start_driver",
                    "rviz",
                    "headless_mode",
                    "bed_frame_file",
                )
            }
            | {"calibration_file": calibration, "air_print_height_mm": air}
        ).items(),
    )
    actions = [
        LogInfo(msg=f"Run output directory: {output}"),
        robot,
        Node(
            package="move_robot",
            executable="atomslicer_extruder",
            output="screen",
            parameters=[{"schedule_prefix": prefix, "enable_motor_output": motor}],
        ),
    ]
    if execute:
        actions.append(
            Node(
                package="move_robot",
                executable="move_ur",
                output="screen",
                parameters=[
                    {
                        "ur_type": "UR16e",
                        "accept_joint_trajectory_commands": True,
                        "use_controller_action": True,
                        "ur16e_execution_profile": "full_print",
                        "require_extruder": motor,
                        "trajectory_command_topic": "/ur16e/target_joint_trajectory",
                        "controller_topic": f"/{controller}/joint_trajectory",
                    }
                ],
            )
        )
    if flag("start_agent"):
        if mode != "real":
            raise ValueError("micro-ROS agent is available only with mode=real")
        actions.append(
            ExecuteProcess(
                cmd=[
                    "ros2",
                    "run",
                    "micro_ros_agent",
                    "micro_ros_agent",
                    "serial",
                    "--dev",
                    get("serial_device") or cfg["printing"]["serial_device"],
                ],
                output="screen",
            )
        )
    if flag("record"):
        actions.append(
            Node(
                package="move_robot",
                executable="print_recorder",
                output="screen",
                parameters=[{"output_file": str(output / "measurements.jsonl")}],
            )
        )
    actions.extend(
        [
            Node(
                package="atomslicer_bridge",
                executable="atomslicer_path_node",
                output="screen",
                parameters=[{"gcode_file": get("gcode_file")}],
            ),
            Node(
                package="move_robot",
                executable="atomslicer_trajectory",
                output="screen",
                parameters=[
                    {
                        "robot_model": "ur16e",
                        "base_frame": "base",
                        "kinematics_params_file": calibration,
                        "tcp_pose_topic": "/atomslicer/tcp_poses_with_travel",
                        "gcode_file": get("gcode_file"),
                        "tool_offset_xyz": offset,
                        "tool_offset_rpy_deg": tool["tcp_to_tool_rpy_deg"],
                        "publish_joint_trajectory": execute,
                        "ur16e_allow_trajectory_publication": execute,
                        "trajectory_command_topic": "/ur16e/target_joint_trajectory",
                        "insert_stationary_extrusion_dwells": True,
                        "extrusion_schedule_prefix": prefix,
                        "joint_trajectory_preview_csv": str(output / "joints.csv"),
                        "continuity_csv_path": str(output / "continuity.csv"),
                        "steps_per_mm": float(cfg["printing"]["steps_per_mm"]),
                        "print_speed_multiplier": float(
                            cfg["printing"]["speed_multiplier"]
                        ),
                        "extrusion_scale_factor": float(
                            cfg["printing"]["extrusion_scale"]
                        ),
                        "approach_duration_sec": float(
                            cfg["printing"]["approach_duration_sec"]
                        ),
                        "joint_velocity_limits_rad_s": [0.5] * 6,
                    }
                ],
            ),
        ]
    )
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory("move_robot"))
    defaults = dict(
        config=str(share / "config/ur16e_print.yaml"),
        mode="fake",
        execute="false",
        extrude="false",
        start_driver="true",
        start_agent="false",
        record="true",
        robot_ip="",
        calibration_file="",
        bed_frame_file="",
        air_print_height_mm="",
        rviz="false",
        headless_mode="false",
        serial_device="",
        gcode_file=str(share / "gcode/hemisphere_atomslicer.gcode"),
        output_dir=str(
            Path.home() / ".ros/atomslicer" / datetime.now().strftime("%Y%m%d_%H%M%S")
        ),
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                k,
                default_value=v,
                **({"choices": ["fake", "real"]} if k == "mode" else {}),
            )
            for k, v in defaults.items()
        ]
        + [OpaqueFunction(function=setup)]
    )
