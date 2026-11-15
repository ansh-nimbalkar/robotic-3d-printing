"""UR16e AtomSlicer printing pipeline.

The pipeline preserves the original ROS 2 execution architecture.

Current stage:
    - AtomSlicer G-code parsing and TCP pose publication.
    - Optional UR16e trajectory planning and diagnostics.
    - Robot execution and extrusion disabled.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    package_share = get_package_share_directory("move_robot")

    default_gcode = os.path.join(
        package_share,
        "gcode",
        "hemisphere_atomslicer.gcode",
    )

    # --------------------------------------------------
    # Launch arguments
    # --------------------------------------------------

    gcode_argument = DeclareLaunchArgument(
        "gcode_file",
        default_value=default_gcode,
        description="Annotated AtomSlicer G-code file",
    )

    planner_argument = DeclareLaunchArgument(
        "enable_planner",
        default_value="false",
        description="Enable preview-only UR16e trajectory planning",
    )

    publication_argument = DeclareLaunchArgument(
        "publish_trajectory",
        default_value="false",
        description=(
            "Explicitly enable UR16e trajectory publication "
            "to the move_ur execution boundary."
        ),
    )

    extruder_preview_argument = DeclareLaunchArgument(
        "enable_extruder_preview",
        default_value="false",
        description="Follow extrusion timing without issuing motor commands",
    )

    # --------------------------------------------------
    # AtomSlicer TCP path generation
    # --------------------------------------------------

    atomslicer_node = Node(
        package="atomslicer_bridge",
        executable="atomslicer_path_node",
        name="atomslicer_path_node",
        output="screen",
        parameters=[{
            "gcode_file": LaunchConfiguration("gcode_file"),
            "path_stride": 1,
            "pose_stride": 200,
            "normal_stride": 500,
            "visualization_scale": 1.0,
        }],
    )

    # --------------------------------------------------
    # UR16e trajectory planner (preview only)
    # --------------------------------------------------

    trajectory_node = Node(
        package="move_robot",
        executable="atomslicer_trajectory",
        name="atomslicer_trajectory",
        output="screen",
        condition=IfCondition(
            LaunchConfiguration("enable_planner")
        ),
        parameters=[{
            "robot_model": "ur16e",
            "tcp_pose_topic": "/atomslicer/tcp_poses_with_travel",
            "joint_state_topic": "/joint_states",
            "base_frame": "base",

            # Process the entire hemisphere trajectory.
            "analysis_stride": 1,
            "max_poses": 0,

            # Retain the original printing speed settings.
            "print_speed_mm_s": 20.0,
            "print_speed_multiplier": 1.0,
            "gcode_file": LaunchConfiguration("gcode_file"),

            # --------------------------------------------------
            # Validated AxisForge nozzle geometry
            # --------------------------------------------------
            #
            # Original AxisForge:
            # tcp_offset_mm = [-65.73, 3.56, 99.38]
            # nozzle_rpy_deg = [180.0, 0.0, 90.0]
            #
            # Converted to AtomSlicer TCP -> UR16e DH tool.
            # Rotation includes the first-deposition tangent
            # alignment for the verified hemisphere G-code.
            #
            # Do not replace with the raw AxisForge offset.
            #
            "tool_offset_xyz": [
                0.055883965537,
                -0.034786332026,
                0.099380000000,
            ],
            "tool_offset_rpy_deg": [
                180.0,
                0.0,
                -35.001367837,
            ],

            # Preview CSV only. No robot command is sent.
            "joint_trajectory_preview_csv":
                "~/.ros/atomslicer/ur16e_hemisphere_joints.csv",

            # Include the original G-code prime/retract operations
            # as stationary intervals in the robot trajectory.
            # This does NOT issue motor commands.
            "insert_stationary_extrusion_dwells": True,

            # Offline extrusion timing and motor-speed diagnostics.
            "extrusion_schedule_prefix":
                "~/.ros/atomslicer/ur16e_hemisphere_offline",
            "extrusion_scale_factor": 1.0,

            "publish_joint_trajectory": ParameterValue(
                LaunchConfiguration("publish_trajectory"),
                value_type=bool,
            ),

            "ur16e_allow_trajectory_publication": ParameterValue(
                LaunchConfiguration("publish_trajectory"),
                value_type=bool,
            ),
            "trajectory_command_topic":
                "/ur16e/target_joint_trajectory",
        }],
    )

    # --------------------------------------------------
    # AtomSlicer extrusion follower (preview only)
    # --------------------------------------------------

    extruder_preview_node = Node(
        package="move_robot",
        executable="atomslicer_extruder",
        name="atomslicer_extruder",
        output="screen",
        condition=IfCondition(
            LaunchConfiguration("enable_extruder_preview")
        ),
        parameters=[{
            "schedule_prefix": os.path.expanduser(
                "~/.ros/atomslicer/ur16e_hemisphere_offline"
            ),

            # No /stepper/speed publisher is created.
            "enable_motor_output": False,
        }],
    )


    return LaunchDescription([
        gcode_argument,
        planner_argument,
        publication_argument,
        extruder_preview_argument,
        atomslicer_node,
        trajectory_node,
        extruder_preview_node,
    ])
