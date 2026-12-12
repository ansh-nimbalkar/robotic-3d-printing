import math
import sys
import time
import json
import uuid
from typing import Optional, Sequence

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32, Float64, Float32MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

import spatialmath as sm

from move_robot.ur10e_kinematics import JOINT_NAMES, UR10eKinematics
from move_robot.ur16e_kinematics import UR16E_LIMITS
from move_robot.trajectory_math import cubic_bounds, ControllerPhase
from move_robot.atomslicer_job import trajectory_id


# builtin_interfaces/Duration.sec is a signed 32-bit integer. This limit is
# far beyond any trajectory duration expected here, but validating it avoids
# creating malformed ROS messages if a bad command is received.
MAX_ROS_DURATION_SECONDS = (2**31) - 1


# Reliable command topics.
RELIABLE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

# Joint states are conventionally published best-effort by the UR driver.
BEST_EFFORT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)


class URcontrol(Node):
    """UR10e execution node used by the existing printing workflow.

    The legacy single-pose interfaces are intentionally preserved. This node
    additionally exposes an optional, safety-gated multi-point JointTrajectory
    input for the AtomSlicer trajectory planner that will be added next.

    The node remains the sole owner of the controller command topic so that
    legacy G-code execution and future AtomSlicer execution share the same
    robot-control boundary.
    """

    def __init__(self):
        super().__init__("ur_control_node")

        # ------------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------------
        self.declare_parameter("ur_type", "UR10e")
        self.declare_parameter("default_duration", 3.0)
        self.declare_parameter("joint_tolerance", 0.001)
        self.declare_parameter(
            "controller_topic",
            "/scaled_joint_trajectory_controller/joint_trajectory",
        )
        self.declare_parameter(
            "trajectory_command_topic",
            "/ur10e/target_joint_trajectory",
        )
        self.declare_parameter("accept_joint_trajectory_commands", False)
        # Opt-in action feedback for a multi-point AtomSlicer trajectory. The
        # original single-pose topic interface remains unchanged.
        self.declare_parameter("use_controller_action", False)
        self.declare_parameter("controller_action_name", "")
        # UR16e lab commissioning only: limited joint-space goals.
        # This is NOT an UR16e Cartesian IK or AtomSlicer trajectory planner.
        self.declare_parameter("ur16e_lab_max_joint_delta_rad", 0.017453292519943295)

        # UR16e execution profiles:
        # - commissioning: existing small joint-space test movements
        # - full_print: complete, validated AtomSlicer joint trajectories
        #
        # Full printing must be explicitly selected when launching move_ur.
        self.declare_parameter("ur16e_execution_profile", "commissioning")
        self.declare_parameter("require_extruder", False)
        self.declare_parameter(
            "speed_scaling_topic", "/speed_scaling_state_broadcaster/speed_scaling"
        )
        self.require_extruder = bool(self.get_parameter("require_extruder").value)
        self._run_id = uuid.uuid4().hex
        self._job_id = ""
        self._extruder_ready = ""
        self._last_extruder_state = None
        self._stopping = False
        self._phase = None
        self._last_action_feedback = None
        self._goal_sent_at = None
        self._scaling = 1.0
        self._scaling_received = None
        self._progress = 0.0

        self.ur_type = self.get_parameter("ur_type").value
        self.ur16e_joint_only = str(self.ur_type).strip().lower() == "ur16e"

        self.ur16e_execution_profile = (
            str(self.get_parameter("ur16e_execution_profile").value).strip().lower()
        )

        if self.ur16e_execution_profile not in ("commissioning", "full_print"):
            raise ValueError(
                "ur16e_execution_profile must be commissioning or full_print"
            )

        if (
            not self.ur16e_joint_only
            and self.ur16e_execution_profile != "commissioning"
        ):
            raise ValueError("full_print profile is only supported for UR16e")

        self.robot_topic_prefix = "/ur16e" if self.ur16e_joint_only else "/ur10e"
        if str(self.ur_type).strip().lower() not in ("ur10e", "ur16e"):
            raise ValueError(f"Unsupported ur_type: {self.ur_type}")
        self.ur16e_lab_max_joint_delta_rad = float(
            self.get_parameter("ur16e_lab_max_joint_delta_rad").value
        )
        if self.ur16e_joint_only and not (
            0.0 < self.ur16e_lab_max_joint_delta_rad <= 0.02
        ):
            raise ValueError("UR16e lab joint delta limit must be in (0, 0.02] rad")
        self.duration = float(self.get_parameter("default_duration").value)
        self.joint_tolerance = float(self.get_parameter("joint_tolerance").value)
        self.controller_topic = self.get_parameter("controller_topic").value
        self.trajectory_command_topic = self.get_parameter(
            "trajectory_command_topic"
        ).value
        self.accept_joint_trajectory_commands = bool(
            self.get_parameter("accept_joint_trajectory_commands").value
        )
        self.use_controller_action = bool(
            self.get_parameter("use_controller_action").value
        )
        action_override = str(
            self.get_parameter("controller_action_name").value
        ).strip()
        # For the existing driver topic /<controller>/joint_trajectory, the
        # corresponding FollowJointTrajectory action is /<controller>/follow_joint_trajectory.
        if not self.controller_topic.endswith("/joint_trajectory"):
            if self.use_controller_action and not action_override:
                raise ValueError(
                    "controller_topic must end in /joint_trajectory or "
                    "controller_action_name must be set explicitly"
                )
        self.controller_action_name = action_override or (
            self.controller_topic.rsplit("/", 1)[0] + "/follow_joint_trajectory"
        )
        if self.use_controller_action and not self.accept_joint_trajectory_commands:
            raise ValueError(
                "use_controller_action requires accept_joint_trajectory_commands:=true"
            )
        if self.ur16e_joint_only:
            if not (
                self.use_controller_action and self.accept_joint_trajectory_commands
            ):
                raise ValueError(
                    "UR16e commissioning requires opt-in action-backed trajectory input"
                )
            if self.trajectory_command_topic.startswith("/ur10e/"):
                raise ValueError(
                    "UR16e requires a separate /ur16e/ trajectory command topic"
                )

        if not self._is_valid_duration(self.duration):
            raise ValueError("default_duration must be finite and greater than zero")
        if not math.isfinite(self.joint_tolerance) or self.joint_tolerance <= 0.0:
            raise ValueError("joint_tolerance must be finite and greater than zero")

        self.get_logger().info(
            f"UR control node started for {self.ur_type}; controller={self.controller_topic}"
        )

        # ------------------------------------------------------------------
        # Runtime state
        # ------------------------------------------------------------------
        self.current_xyz = np.zeros(3, dtype=float)
        self.is_moving = False
        self.target_q: Optional[np.ndarray] = None
        self.has_joint_state = False
        self.current_q = None
        self.joint_state_received_monotonic = None
        self.current_joint_velocities = None
        # Action state is separate from the original final-joint-tolerance
        # heuristic. Goal acceptance, result and cancellation are authoritative
        # for this optional multi-point execution mode.
        self._action_pending = False
        self._active_action_goal = None
        self._cancel_requested = False
        self._action_goal_duration_sec = 0.0
        self._action_last_log_ns = None
        self._action_target_q = None
        # Full-print execution state.
        # Prevent a complete print job from being submitted twice
        # during the same move_ur session.
        self._ur16e_full_job_consumed = False
        # Single pending full-print command.
        # Dispatched on the next fresh /joint_states callback.
        self._pending_full_print_trajectory = None
        self._pending_full_print_queued_at = None

        self.toggle_log = True
        self.shutdown_requested = False
        self.shutdown_delay = 4.0
        self.shutdown_timer = None

        # ------------------------------------------------------------------
        # Shared UR10e kinematics
        # ------------------------------------------------------------------
        # One source of truth is shared with the AtomSlicer reachability and
        # trajectory-planning nodes.  Keep a second model instance for the
        # legacy FK/reporting state so command-side IK cannot mutate it.
        self.kinematics = None
        self.robot_DH = None
        self.robot = None
        if self.ur16e_joint_only:
            self.get_logger().warn(
                f"UR16e execution profile: {self.ur16e_execution_profile}. "
                "UR10e FK/IK and legacy Cartesian inputs are disabled. "
                "Controller action feedback and cancellation remain enabled."
            )
        else:
            self.kinematics = UR10eKinematics()
            self.robot_DH = self.kinematics.robot
            self.robot = UR10eKinematics.create_model()
            initial_q = np.asarray(self.robot_DH.q, dtype=float).copy()
            self.robot.q = initial_q.copy()
            self.robot_DH.q = initial_q.copy()
            self.get_logger().info(
                "Using shared nominal UR10e DH kinematics from Universal Robots "
                "manufacturer parameters."
            )

        # ------------------------------------------------------------------
        # Subscribers - legacy interfaces remain unchanged
        # ------------------------------------------------------------------
        self.duration_sub = self.create_subscription(
            Float32,
            "/ur10e/movement_duration",
            self.get_duration,
            RELIABLE_QOS,
        )
        self.joint_states_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.get_current_joint_states,
            BEST_EFFORT_QOS,
        )
        # UR16e must not accept legacy UR10e Cartesian/single-joint target inputs.
        self.xyz_pose_sub = None
        self.joint_pose_sub = None
        if not self.ur16e_joint_only:
            self.xyz_pose_sub = self.create_subscription(
                Twist, "/ur10e/point_pose", self.get_XYZ_pos, RELIABLE_QOS
            )
            self.joint_pose_sub = self.create_subscription(
                Float32MultiArray, "/ur10e/target_joint_pose", self.get_joint_pos, 10
            )
        self.toggle_log_sub = self.create_subscription(
            Bool,
            "/kb/toggle_log",
            self.toggle_log_callback,
            10,
        )
        self.shutdown_sub = self.create_subscription(
            Bool,
            "/kb/shutdown",
            self.shutdown_callback,
            10,
        )

        # The multi-point interface is deliberately disabled by default. It is
        # enabled explicitly once an AtomSlicer trajectory has passed offline
        # reachability and continuity validation.
        self.trajectory_command_sub = None
        if self.accept_joint_trajectory_commands:
            self.trajectory_command_sub = self.create_subscription(
                JointTrajectory,
                self.trajectory_command_topic,
                self.get_joint_trajectory,
                RELIABLE_QOS,
            )
            self.get_logger().warn(
                "Multi-point JointTrajectory execution input is ENABLED on "
                f"{self.trajectory_command_topic}."
            )

        # ------------------------------------------------------------------
        # Publishers
        # ------------------------------------------------------------------
        self.joint_pose_pub_ = self.create_publisher(
            JointTrajectory,
            self.controller_topic,
            10,
        )
        self.goal_pub_ = self.create_publisher(
            Float32MultiArray,
            f"{self.robot_topic_prefix}/joint_goal",
            10,
        )
        self.calc_pose_pub_ = self.create_publisher(
            Float32MultiArray,
            f"{self.robot_topic_prefix}/calculated_xyz",
            10,
        )
        self.robot_info_pub_ = self.create_publisher(
            String,
            f"{self.robot_topic_prefix}/robot_log",
            10,
        )
        self.is_moving_pub_ = self.create_publisher(
            Bool,
            f"{self.robot_topic_prefix}/is_moving",
            10,
        )

        # Preserve the existing publication rates to avoid changing the legacy
        # G-code interpreter behaviour in this integration step.
        self.log_timer = (
            None
            if self.ur16e_joint_only
            else self.create_timer(0.005, self.send_log_data)
        )
        self.is_moving_timer = self.create_timer(0.002, self.publish_is_moving)
        self.execution_status_pub_ = self.create_publisher(
            String,
            f"{self.robot_topic_prefix}/atomslicer_execution_status",
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ),
        )
        self.execution_progress_pub_ = self.create_publisher(
            Float32, f"{self.robot_topic_prefix}/atomslicer_execution_progress_sec", 10
        )
        self.execution_sample_pub_ = self.create_publisher(
            String,
            f"{self.robot_topic_prefix}/atomslicer_execution",
            QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.create_subscription(
            String,
            "/ur16e/atomslicer_extruder_state",
            self._extruder_state_callback,
            10,
        )
        self.create_subscription(
            Float64,
            str(self.get_parameter("speed_scaling_topic").value),
            self._scaling_callback,
            10,
        )
        self.create_timer(0.1, self._execution_watchdog)
        self._controller_action_client = None
        self._cancel_action_sub = None
        if self.use_controller_action:
            self._controller_action_client = ActionClient(
                self, FollowJointTrajectory, self.controller_action_name
            )
            self._cancel_action_sub = self.create_subscription(
                Bool,
                f"{self.robot_topic_prefix}/cancel_atomslicer_trajectory",
                self._cancel_action_callback,
                RELIABLE_QOS,
            )
            self.get_logger().warn(
                "AtomSlicer multi-point action mode ENABLED: "
                f"{self.controller_action_name}. No extrusion is commanded."
            )
        self._publish_execution_status("IDLE")

    # ----------------------------------------------------------------------
    # Generic validation helpers
    # ----------------------------------------------------------------------
    @staticmethod
    def _is_valid_duration(seconds: float) -> bool:
        return (
            math.isfinite(seconds)
            and seconds > 0.0
            and seconds <= MAX_ROS_DURATION_SECONDS
        )

    @staticmethod
    def _set_ros_duration(duration_msg, seconds: float) -> None:
        """Populate a builtin_interfaces/Duration from floating-point seconds."""
        if not URcontrol._is_valid_duration(seconds):
            raise ValueError(f"Invalid duration: {seconds}")

        whole_seconds = int(math.floor(seconds))
        nanoseconds = int(round((seconds - whole_seconds) * 1_000_000_000))

        # Rounding can produce exactly 1e9 ns.
        if nanoseconds >= 1_000_000_000:
            whole_seconds += 1
            nanoseconds -= 1_000_000_000

        duration_msg.sec = whole_seconds
        duration_msg.nanosec = nanoseconds

    @staticmethod
    def _duration_to_seconds(duration_msg) -> float:
        return float(duration_msg.sec) + float(duration_msg.nanosec) * 1e-9

    @staticmethod
    def _validate_joint_vector(q: Sequence[float]) -> Optional[np.ndarray]:
        return UR10eKinematics.validate_joint_vector(q)

    def _joint_limits_satisfied(self, q: np.ndarray) -> bool:
        if self.ur16e_joint_only:
            # Nominal +/-360-degree guard, additionally subject to the real
            # controller and URDF's physical joint limits.
            return bool(
                np.all(np.isfinite(q)) and np.all(np.abs(q) <= UR16E_LIMITS + 1e-9)
            )
        return self.kinematics.joint_limits_satisfied(q)

    def _ur16e_lab_trajectory_ok(self, trajectory: JointTrajectory) -> bool:
        """Only permit a tiny, slow command from a fresh physical joint state."""
        if not self.ur16e_joint_only:
            return True
        if (
            not self.has_joint_state
            or self.current_q is None
            or self.joint_state_received_monotonic is None
            or time.monotonic() - self.joint_state_received_monotonic > 0.5
        ):
            self.get_logger().error(
                "UR16e LAB: no fresh, complete /joint_states; rejected"
            )
            return False
        if not 1 <= len(trajectory.points) <= 3:
            self.get_logger().error("UR16e LAB: only 1-3 trajectory points allowed")
            return False
        durations = [
            self._duration_to_seconds(p.time_from_start) for p in trajectory.points
        ]
        if durations[0] < 1.0 or durations[-1] > 15.0:
            self.get_logger().error(
                "UR16e LAB: first point >=1s and final <=15s required"
            )
            return False
        if (
            np.max(np.abs(np.asarray(trajectory.points[0].positions) - self.current_q))
            > 0.005
        ):
            self.get_logger().error(
                "UR16e LAB: first goal must match current joint state"
            )
            return False
        q_previous = self.current_q
        t_previous = 0.0
        for point in trajectory.points:
            q = np.asarray(point.positions, dtype=float)
            if np.max(np.abs(q - self.current_q)) > self.ur16e_lab_max_joint_delta_rad:
                self.get_logger().error(
                    "UR16e LAB: proposed movement exceeds joint delta guard"
                )
                return False
            if point.velocities and np.max(np.abs(point.velocities)) > 1e-9:
                self.get_logger().error(
                    "UR16e LAB: nonzero waypoint velocity forbidden"
                )
                return False
            t = self._duration_to_seconds(point.time_from_start)
            if t - t_previous < 0.002 - 1e-8:
                self.get_logger().error("UR16e LAB: interval below 2 ms")
                return False
            if point.accelerations or point.effort:
                return False
            try:
                _, _, peak_v, peak_a = cubic_bounds(
                    np.array([q_previous, q]),
                    np.zeros((2, 6)),
                    np.array([t_previous, t]),
                )
            except ValueError:
                return False
            if np.max(peak_v) > 0.015 + 1e-8 or np.max(peak_a) > 2.0 + 1e-8:
                self.get_logger().error(
                    "UR16e LAB: cubic velocity/acceleration too high"
                )
                return False
            if np.max(np.abs(q - q_previous)) / (t - t_previous) > 0.01:
                self.get_logger().error(
                    "UR16e LAB: requested average joint rate too high"
                )
                return False
            q_previous, t_previous = q, t
        return True

    def _ur16e_full_job_trajectory_ok(self, trajectory: JointTrajectory) -> bool:
        """Validate a complete UR16e joint trajectory before action execution.

        Checks current state, approach, timestamps, joint continuity and
        cubic interpolation velocity/acceleration.

        This is joint-space validation, NOT calibrated FK or collision
        validation. Physical clearance must be approved separately.
        """
        if not self.ur16e_joint_only:
            return True

        age = (
            None
            if self.joint_state_received_monotonic is None
            else time.monotonic() - self.joint_state_received_monotonic
        )

        if (
            not self.has_joint_state
            or self.current_q is None
            or age is None
            or age > 0.5
            or age < 0.0
        ):
            self.get_logger().error("UR16e FULL PRINT: live joint state missing/stale")
            return False

        if (
            self.current_joint_velocities is None
            or np.max(np.abs(self.current_joint_velocities)) > 0.01
        ):
            self.get_logger().error("UR16e FULL PRINT: robot must be stationary")
            return False

        points = trajectory.points

        if not points or any(len(p.velocities) != 6 for p in points):
            self.get_logger().error(
                "UR16e FULL PRINT: six velocities required per point"
            )
            return False

        t = np.asarray(
            [self._duration_to_seconds(p.time_from_start) for p in points],
            dtype=float,
        )
        q = np.asarray([p.positions for p in points], dtype=float)
        v = np.asarray([p.velocities for p in points], dtype=float)

        if (
            q.shape != (len(points), 6)
            or v.shape != q.shape
            or not np.all(np.isfinite(t))
            or not np.all(np.isfinite(q))
            or not np.all(np.isfinite(v))
        ):
            self.get_logger().error("UR16e FULL PRINT: invalid trajectory arrays")
            return False

        # First trajectory point includes the planned approach.
        # Reject a large unverified movement from the current state.
        if t[0] < 1.0 or t[-1] > 7200.0 or np.max(np.abs(q[0] - self.current_q)) > 0.35:
            self.get_logger().error(
                "UR16e FULL PRINT: unsafe approach or total duration; "
                "replan from the current robot state (never reuse an old CSV)"
            )
            return False

        if np.max(np.abs(v[-1])) > 1e-3:
            self.get_logger().error("UR16e FULL PRINT: final velocity must be zero")
            return False

        # Include the current stationary joint state at t=0.
        q_all = np.vstack((self.current_q, q))
        v_all = np.vstack((np.zeros(6, dtype=float), v))
        try:
            low, high, _, _ = cubic_bounds(q_all, v_all, np.r_[0.0, t])
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return False
        if np.any(low < -UR16E_LIMITS - 1e-9) or np.any(high > UR16E_LIMITS + 1e-9):
            self.get_logger().error(
                "UR16e FULL PRINT: cubic joint position exceeds limits"
            )
            return False

        dt = np.diff(np.r_[0.0, t])
        dq = np.diff(q_all, axis=0)

        if np.any(dt < 0.002 - 1e-8):
            self.get_logger().error("UR16e FULL PRINT: interval below 2 ms")
            return False

        if len(dq) > 1 and np.max(np.abs(dq[1:])) > 0.35:
            self.get_logger().error(
                "UR16e FULL PRINT: excessive consecutive joint step"
            )
            return False

        # Exact cubic-Hermite acceleration at segment endpoints.
        span = dt[:, None]

        a_start = 6.0 * dq / span**2 - (4.0 * v_all[:-1] + 2.0 * v_all[1:]) / span

        a_end = -6.0 * dq / span**2 + (2.0 * v_all[:-1] + 4.0 * v_all[1:]) / span

        peak_acc = float(np.max(np.abs(np.stack((a_start, a_end)))))

        # Check interior velocity extrema where acceleration is zero.
        da = a_end - a_start

        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.divide(
                -a_start,
                da,
                out=np.zeros_like(da),
                where=np.abs(da) > 1e-12,
            )

        inside = (u > 0.0) & (u < 1.0)

        v_ext = v_all[:-1] + span * (a_start * u + 0.5 * da * u * u)
        v_ext = np.where(inside, v_ext, 0.0)

        peak_vel = float(max(np.max(np.abs(v_all)), np.max(np.abs(v_ext))))

        # Conservative application-level software limits.
        # These are not a substitute for UR hardware safety limits.
        if peak_vel > 0.50 + 1e-6 or peak_acc > 2.0 + 1e-6:
            self.get_logger().error(
                "UR16e FULL PRINT: velocity/acceleration outside "
                f"software limits: {peak_vel:.3f} rad/s, "
                f"{peak_acc:.3f} rad/s^2"
            )
            return False

        self.get_logger().info(
            f"UR16e FULL PRINT validated: {len(points)} points, "
            f"{t[-1]:.1f} s; cubic peaks={peak_vel:.3f} rad/s, "
            f"{peak_acc:.3f} rad/s^2; no extrusion commanded"
        )

        return True

    # ----------------------------------------------------------------------
    # Existing keyboard / lifecycle callbacks
    # ----------------------------------------------------------------------
    def toggle_log_callback(self, _msg):
        self.toggle_log = not self.toggle_log

    def shutdown_callback(self, msg):
        if not msg.data:
            return

        if self.shutdown_timer is not None:
            return

        self.begin_stop("shutdown requested")
        self.get_logger().info(
            f"Received shutdown signal. Exiting in {self.shutdown_delay} seconds."
        )
        self.shutdown_timer = self.create_timer(
            self.shutdown_delay,
            self.set_shutdown_flag,
        )

    def set_shutdown_flag(self):
        self.shutdown_requested = True
        if self.shutdown_timer is not None:
            self.destroy_timer(self.shutdown_timer)
            self.shutdown_timer = None

    def send_log_data(self):
        log_msg = String()
        log_msg.data = (
            f"{self.ur_type},{self.current_xyz[0]},{self.current_xyz[1]},"
            f"{self.current_xyz[2]},{self.duration}"
        )
        self.robot_info_pub_.publish(log_msg)

    # ----------------------------------------------------------------------
    # Legacy command callbacks
    # ----------------------------------------------------------------------
    def get_duration(self, data):
        requested_duration = float(data.data)
        if not self._is_valid_duration(requested_duration):
            self.get_logger().error(
                f"Rejected invalid movement duration: {requested_duration}"
            )
            return

        self.duration = requested_duration

    def get_current_joint_states(self, data):
        """Update the RTB models using joint names, never array position order."""
        if len(data.name) != len(data.position):
            self.get_logger().error(
                "Rejected /joint_states message: name and position lengths differ."
            )
            return

        joint_positions = dict(zip(data.name, data.position))
        missing = [name for name in JOINT_NAMES if name not in joint_positions]

        if missing:
            self.get_logger().error(
                "Rejected /joint_states message; missing joints: " + ", ".join(missing)
            )
            return

        q = np.array([joint_positions[name] for name in JOINT_NAMES], dtype=float)
        if not np.all(np.isfinite(q)):
            self.get_logger().error(
                "Rejected /joint_states message containing non-finite positions."
            )
            return

        self.current_q = q.copy()
        self.current_joint_velocities = None
        if len(data.velocity) == len(data.name):
            joint_velocities = dict(zip(data.name, data.velocity))
            v = np.asarray([joint_velocities[n] for n in JOINT_NAMES], dtype=float)
            if np.all(np.isfinite(v)):
                self.current_joint_velocities = v
        self.joint_state_received_monotonic = time.monotonic()
        self.has_joint_state = True

        # Dispatch a pending full-print job using this fresh state.
        if self._pending_full_print_trajectory is not None and not self._stopping:
            trajectory = self._pending_full_print_trajectory
            queued_at = self._pending_full_print_queued_at

            if queued_at is not None and time.monotonic() - queued_at <= 2.0:
                if self.require_extruder and self._extruder_ready != self._job_id:
                    return
                if not self._controller_action_client.server_is_ready():
                    return

            self._pending_full_print_trajectory = None
            self._pending_full_print_queued_at = None

            # Reject old queued commands after communication loss.
            if queued_at is None or time.monotonic() - queued_at > 2.0:
                self.get_logger().error("UR16e full-print command expired.")
                self._publish_execution_status("REJECTED_STALE_COMMAND")

            elif self._ur16e_full_job_trajectory_ok(trajectory):
                # Consume before sending: prevents automatic replay
                # even if the action server rejects the goal.
                self._ur16e_full_job_consumed = True
                self._send_controller_action(trajectory)

            else:
                self._publish_execution_status("REJECTED_FULL_PRINT_VALIDATION")

        if not self.ur16e_joint_only:
            self.robot.q = q.copy()
            self.robot_DH.q = q.copy()
            self.calculate_current_xyz()

        # Action completion cannot be inferred from joint tolerance alone.
        # Wait for the controller's explicit result in action mode.
        if self._action_pending or self._active_action_goal is not None:
            return

        if self.is_moving and self.target_q is not None:
            error = float(np.linalg.norm(q - self.target_q))

            if error < self.joint_tolerance:
                if self.toggle_log:
                    self.get_logger().info(
                        f"Goal reached (joint error norm: {error:.6f} rad)."
                    )

                self.is_moving = False
                self.target_q = None

    def calculate_current_xyz(self):
        """Publish current end-effector translation in millimetres."""
        if self.ur16e_joint_only:
            return  # No UR16e FK model has been installed here.
        try:
            translation = np.asarray(self.robot.fkine(self.robot.q).t, dtype=float)
        except Exception as exc:  # RTB model errors should not kill the ROS node.
            self.get_logger().error(f"Forward kinematics failed: {exc}")
            return

        if translation.size != 3 or not np.all(np.isfinite(translation)):
            self.get_logger().error(
                "Forward kinematics returned an invalid translation."
            )
            return

        self.current_xyz = translation * 1000.0

        pose_msg = Float32MultiArray()
        pose_msg.data = self.current_xyz.tolist()
        self.calc_pose_pub_.publish(pose_msg)

    def get_joint_pos(self, data):
        if self.ur16e_joint_only:
            self.get_logger().error("UR16e LAB: legacy UR10e joint interface disabled")
            return
        q_degrees = self._validate_joint_vector(data.data)
        if q_degrees is None:
            self.get_logger().error(
                "Rejected /ur10e/target_joint_pose: expected six finite joint values."
            )
            return

        if self.toggle_log:
            print("RECEIVED JOINT TARGET:\n---\nDuration: {}s".format(self.duration))
            for i, angle in enumerate(q_degrees):
                print(f"Q{i + 1}: {angle:.2f} deg")
            print("---")
            sys.stdout.flush()

        self.move_robot(np.deg2rad(q_degrees))

    def get_XYZ_pos(self, data):
        if self.ur16e_joint_only:
            self.get_logger().error("UR16e LAB: legacy UR10e Cartesian IK disabled")
            return
        if not all(
            math.isfinite(value)
            for value in (
                data.linear.x,
                data.linear.y,
                data.linear.z,
                data.angular.x,
                data.angular.y,
                data.angular.z,
            )
        ):
            self.get_logger().error(
                "Rejected /ur10e/point_pose containing non-finite values."
            )
            return

        if data.linear.z < 0.0:
            self.get_logger().error("Rejected target pose with negative Z coordinate.")
            return

        # Legacy point-pose interface uses millimetres and Euler degrees.
        x, y, z = [
            value / 1000.0 for value in (data.linear.x, data.linear.y, data.linear.z)
        ]

        q = self.find_q_pose(
            x,
            y,
            z,
            data.angular.x,
            data.angular.y,
            data.angular.z,
        )

        if q is None:
            self.get_logger().error(
                "Target Cartesian pose is not reachable with the configured UR10e model."
            )
            return

        if self.toggle_log:
            print(
                "RECEIVED CARTESIAN TARGET:\n---\n"
                f"Duration: {self.duration}s\n"
                f"X: {data.linear.x}\nY: {data.linear.y}\nZ: {data.linear.z}\n"
                f"RX: {data.angular.x}\nRY: {data.angular.y}\nRZ: {data.angular.z}\n---"
            )
            sys.stdout.flush()

        self.move_robot(q)

    # ----------------------------------------------------------------------
    # Single-point execution - legacy behaviour preserved
    # ----------------------------------------------------------------------
    def move_robot(self, q):
        if self.ur16e_joint_only:
            self.get_logger().error("UR16e LAB: legacy single-pose interface disabled")
            return False
        q_array = self._validate_joint_vector(q)
        if q_array is None:
            self.get_logger().error(
                "Rejected robot command: expected six finite joint positions."
            )
            return False

        if not self._joint_limits_satisfied(q_array):
            self.get_logger().error(
                "Rejected robot command outside model joint limits."
            )
            return False

        if not self._is_valid_duration(self.duration):
            self.get_logger().error(
                f"Rejected robot command with invalid duration: {self.duration}"
            )
            return False

        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)

        point = JointTrajectoryPoint()
        point.positions = q_array.tolist()
        self._set_ros_duration(point.time_from_start, self.duration)
        trajectory.points = [point]

        if not self._publish_validated_trajectory(trajectory):
            return False

        if self.toggle_log:
            print(f"SENT ROBOT:\n---\nDuration: {self.duration}s")
            for i, angle in enumerate(q_array):
                print(f"Q{i + 1}: {np.rad2deg(angle):.2f} deg")
            print("---")
            sys.stdout.flush()

        return True

    # ----------------------------------------------------------------------
    # Multi-point execution boundary for the upcoming AtomSlicer planner
    # ----------------------------------------------------------------------

    def get_joint_trajectory(self, msg):
        """Forward a validated trajectory through the existing controller."""

        if self._stopping:
            self.get_logger().error("Rejected trajectory: shutdown/stop in progress")
            return
        # Never overlap controller goals.
        if self._action_pending or self._active_action_goal is not None:
            self.get_logger().error(
                "Rejected trajectory: controller action already active."
            )
            return

        full_print = (
            self.ur16e_joint_only and self.ur16e_execution_profile == "full_print"
        )

        # A full print can only be submitted once per node session.
        if full_print:
            if (
                self._ur16e_full_job_consumed
                or self._pending_full_print_trajectory is not None
            ):
                self.get_logger().error(
                    "UR16e full-print job already queued or attempted."
                )
                return

        # Preserve the original trajectory normalization.
        trajectory = self._normalise_joint_trajectory(msg)
        if trajectory is None:
            return

        if full_print:
            # Wait for the next actual joint-state callback.
            # This avoids a stale-state check immediately after
            # processing a large 16081-point ROS message.
            self._pending_full_print_trajectory = trajectory
            self._pending_full_print_queued_at = time.monotonic()
            self._job_id = trajectory_id(trajectory)
            self._extruder_ready = ""

            self._publish_execution_status(
                "PREPARING" if self.require_extruder else "WAITING_FOR_JOINT_STATE"
            )

            self.get_logger().info(
                f"UR16e full-print trajectory received: "
                f"{len(trajectory.points)} points."
            )
            return

        # Original commissioning / UR10e execution behaviour.
        if not self._ur16e_lab_trajectory_ok(trajectory):
            return

        if self.use_controller_action:
            self._send_controller_action(trajectory)
        else:
            self._publish_validated_trajectory(trajectory)

    def _normalise_joint_trajectory(
        self,
        msg: JointTrajectory,
    ) -> Optional[JointTrajectory]:
        if not msg.points:
            self.get_logger().error("Rejected empty JointTrajectory command.")
            return None

        if len(msg.joint_names) != len(JOINT_NAMES):
            self.get_logger().error(
                "Rejected JointTrajectory: expected exactly six joint names."
            )
            return None

        if len(set(msg.joint_names)) != len(msg.joint_names):
            self.get_logger().error(
                "Rejected JointTrajectory containing duplicate joint names."
            )
            return None

        if set(msg.joint_names) != set(JOINT_NAMES):
            self.get_logger().error(
                "Rejected JointTrajectory with unexpected joint names: "
                + ", ".join(msg.joint_names)
            )
            return None

        source_index = {name: i for i, name in enumerate(msg.joint_names)}
        reorder = [source_index[name] for name in JOINT_NAMES]

        normalised = JointTrajectory()
        normalised.header = msg.header
        normalised.joint_names = list(JOINT_NAMES)

        previous_time = -1.0

        for point_index, source_point in enumerate(msg.points):
            if self.ur16e_joint_only and (
                source_point.accelerations or source_point.effort
            ):
                self.get_logger().error(
                    "UR16e accepts position/velocity trajectories only; "
                    "accelerations and effort must be empty"
                )
                return None
            if len(source_point.positions) != len(JOINT_NAMES):
                self.get_logger().error(
                    f"Rejected JointTrajectory point {point_index}: "
                    "positions must contain six values."
                )
                return None

            def reorder_optional(values, field_name):
                if len(values) == 0:
                    return []
                if len(values) != len(JOINT_NAMES):
                    raise ValueError(
                        f"{field_name} must be empty or contain six values"
                    )
                reordered = [float(values[i]) for i in reorder]
                if not np.all(np.isfinite(reordered)):
                    raise ValueError(f"{field_name} contains non-finite values")
                return reordered

            try:
                positions = [float(source_point.positions[i]) for i in reorder]
                if not np.all(np.isfinite(positions)):
                    raise ValueError("positions contains non-finite values")

                velocities = reorder_optional(source_point.velocities, "velocities")
                accelerations = reorder_optional(
                    source_point.accelerations,
                    "accelerations",
                )
                effort = reorder_optional(source_point.effort, "effort")
            except (TypeError, ValueError, IndexError) as exc:
                self.get_logger().error(
                    f"Rejected JointTrajectory point {point_index}: {exc}"
                )
                return None

            q = np.asarray(positions, dtype=float)
            if not self._joint_limits_satisfied(q):
                self.get_logger().error(
                    f"Rejected JointTrajectory point {point_index}: "
                    "joint limits exceeded."
                )
                return None

            if source_point.time_from_start.nanosec >= 1_000_000_000:
                self.get_logger().error(
                    f"Rejected JointTrajectory point {point_index}: invalid nanoseconds."
                )
                return None

            point_time = self._duration_to_seconds(source_point.time_from_start)
            if point_time < 0.0 or not math.isfinite(point_time):
                self.get_logger().error(
                    f"Rejected JointTrajectory point {point_index}: invalid timestamp."
                )
                return None

            if point_index > 0 and point_time <= previous_time:
                self.get_logger().error(
                    f"Rejected JointTrajectory point {point_index}: "
                    "time_from_start must be strictly increasing."
                )
                return None

            previous_time = point_time

            target_point = JointTrajectoryPoint()
            target_point.positions = positions
            target_point.velocities = velocities
            target_point.accelerations = accelerations
            target_point.effort = effort
            target_point.time_from_start = source_point.time_from_start
            normalised.points.append(target_point)

        if previous_time <= 0.0:
            self.get_logger().error(
                "Rejected JointTrajectory: final time_from_start must be greater than zero."
            )
            return None

        return normalised

    def _publish_validated_trajectory(self, trajectory: JointTrajectory) -> bool:
        """Publish an already-validated trajectory and update node state."""
        if self._action_pending or self._active_action_goal is not None:
            self.get_logger().error(
                "Rejected legacy topic command while AtomSlicer action is active."
            )
            return False
        final_q = np.asarray(trajectory.points[-1].positions, dtype=float)
        self.target_q = final_q.copy()
        self.is_moving = True

        self.joint_pose_pub_.publish(trajectory)

        # Preserve the legacy final-goal topic for existing logging/monitoring.
        goal_msg = Float32MultiArray()
        goal_msg.data = final_q.tolist()
        self.goal_pub_.publish(goal_msg)

        if self.toggle_log:
            self.get_logger().info(
                "New trajectory command published; robot marked as moving."
            )
        return True

    # ----------------------------------------------------------------------
    # Optional action-backed multi-point execution. Never drives extrusion.
    # ----------------------------------------------------------------------
    def _publish_execution_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.execution_status_pub_.publish(msg)
        self._status = text
        self._publish_execution_sample()

    def _publish_execution_sample(self, **extra):
        payload = dict(
            run_id=self._run_id,
            job_id=self._job_id,
            status=self._status,
            progress_sec=self._progress,
            scaling=self._scaling,
            stamp_sec=self.get_clock().now().nanoseconds * 1e-9,
        )
        payload.update(extra)
        self.execution_sample_pub_.publish(
            String(data=json.dumps(payload, allow_nan=False))
        )

    def _scaling_callback(self, msg):
        value = float(msg.data) / 100.0  # UR broadcaster publishes percent.
        if math.isfinite(value) and 0 <= value <= 1:
            self._scaling = value
            self._scaling_received = time.monotonic()

    def _extruder_state_callback(self, msg):
        try:
            state = json.loads(msg.data)
            if state["run_id"] != self._run_id or state["job_id"] != self._job_id:
                return
            self._last_extruder_state = time.monotonic()
            if state["status"] == "READY":
                self._extruder_ready = self._job_id
            elif self.require_extruder and state["status"] == "FAULT":
                self.begin_stop("extruder fault: " + state.get("reason", "unknown"))
        except (ValueError, KeyError, TypeError):
            self.get_logger().error("Malformed extruder state")

    def _execution_watchdog(self):
        if self._active_action_goal is not None:
            if self.require_extruder and (
                self._last_extruder_state is None
                or time.monotonic() - self._last_extruder_state > 0.5
            ):
                self._request_action_cancel("extruder heartbeat lost")
            if (
                self._last_action_feedback is not None
                and time.monotonic() - self._last_action_feedback > 1.0
            ):
                self._request_action_cancel("controller feedback lost")
        elif self._action_pending and self._goal_sent_at is not None:
            if (
                time.monotonic() - self._goal_sent_at > 10
                and not self._cancel_requested
            ):
                self._request_action_cancel("controller acceptance timed out")

    def begin_stop(self, reason):
        self._stopping = True
        self._pending_full_print_trajectory = None
        self._pending_full_print_queued_at = None
        self._publish_execution_status("STOPPING")
        if self._action_pending or self._active_action_goal is not None:
            self._request_action_cancel(reason)

    def stop_and_wait(self, timeout=3.0):
        self.begin_stop("process shutdown")
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            if not self._action_pending and self._active_action_goal is None:
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        if self._action_pending or self._active_action_goal is not None:
            self.get_logger().error(
                "Controller termination unconfirmed; use pendant stop"
            )
            return False
        return True

    def _send_controller_action(self, trajectory: JointTrajectory) -> None:
        """Send once, with acceptance and result feedback instead of topic fire-and-forget."""
        if (
            self._stopping
            or self._action_pending
            or self._active_action_goal is not None
        ):
            self.get_logger().error("Rejected duplicate action trajectory.")
            return
        if not self._controller_action_client.wait_for_server(timeout_sec=0.0):
            self.get_logger().error(
                f"Controller action {self.controller_action_name} unavailable; "
                "trajectory NOT sent. Check the active controller first."
            )
            self._publish_execution_status("REJECTED_ACTION_SERVER_UNAVAILABLE")
            return

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        self._job_id = trajectory_id(trajectory)
        self._progress = 0.0
        self._phase = ControllerPhase(
            [0.0]
            + [self._duration_to_seconds(p.time_from_start) for p in trajectory.points],
            [self.current_q.tolist()] + [p.positions for p in trajectory.points],
            [[0.0] * 6] + [p.velocities or [0.0] * 6 for p in trajectory.points],
        )
        self._goal_sent_at = time.monotonic()
        self._last_action_feedback = self._goal_sent_at
        self._action_goal_duration_sec = self._duration_to_seconds(
            trajectory.points[-1].time_from_start
        )
        self._action_target_q = np.asarray(
            trajectory.points[-1].positions, dtype=float
        ).copy()
        self._action_pending = True
        self._cancel_requested = False
        self._action_last_log_ns = None
        self._publish_execution_status("WAITING_FOR_CONTROLLER_ACCEPTANCE")
        try:
            future = self._controller_action_client.send_goal_async(
                goal, feedback_callback=self._on_controller_action_feedback
            )
            future.add_done_callback(self._on_controller_action_response)
        except Exception as exc:
            self._action_pending = False
            self._action_target_q = None
            # Prevent accidental replay of a complete print job.
            # Restarting the execution node explicitly rearms it.
            self._ur16e_full_job_consumed = True
            self._publish_execution_status("ERROR_SENDING_GOAL")
            self.get_logger().error(f"Failed to send trajectory action goal: {exc}")

    def _on_controller_action_response(self, future) -> None:
        self._action_pending = False
        try:
            handle = future.result()
        except Exception as exc:
            self.get_logger().error(f"Controller action acceptance failed: {exc}")
            self._publish_execution_status("ERROR_ACCEPTING_GOAL")
            self._action_target_q = None
            self._cancel_requested = False
            return
        if not handle.accepted:
            self.get_logger().error("Controller REJECTED AtomSlicer trajectory goal.")
            self._publish_execution_status("REJECTED_BY_CONTROLLER")
            self._action_target_q = None
            self._cancel_requested = False
            return

        self._active_action_goal = handle
        self.is_moving = True
        # Preserve the original execution boundary's final-joint-goal topic,
        # but publish it only once the controller has accepted the action.
        self.target_q = self._action_target_q.copy()
        goal_msg = Float32MultiArray()
        goal_msg.data = self.target_q.tolist()
        self.goal_pub_.publish(goal_msg)
        self.get_logger().info(
            "Controller ACCEPTED AtomSlicer trajectory; "
            f"planned duration={self._action_goal_duration_sec:.3f} s."
        )
        self._publish_execution_status("ACTIVE")
        try:
            result_future = handle.get_result_async()
            result_future.add_done_callback(self._on_controller_action_result)
        except Exception as exc:
            self.get_logger().error(
                f"Cannot monitor accepted trajectory action: {exc}. "
                "Requesting cancellation."
            )
            self._request_action_cancel("result monitoring unavailable")
            return
        if self._cancel_requested:
            self._cancel_requested = False
            self._request_action_cancel("cancel requested before goal acceptance")

    def _on_controller_action_feedback(self, feedback_msg) -> None:
        if self._active_action_goal is None:
            return
        feedback = feedback_msg.feedback
        self._last_action_feedback = time.monotonic()
        names = list(feedback.joint_names)
        if (
            len(names) != 6
            or set(names) != set(JOINT_NAMES)
            or len(feedback.desired.positions) != 6
        ):
            self._request_action_cancel(
                "invalid controller feedback joint names/positions"
            )
            return
        order = [names.index(name) for name in JOINT_NAMES]
        desired = [feedback.desired.positions[i] for i in order]
        raw_time = self._duration_to_seconds(feedback.desired.time_from_start)
        stamp = feedback.header.stamp.sec + feedback.header.stamp.nanosec * 1e-9
        scaled = "/scaled_joint_trajectory_controller/" in self.controller_action_name
        fresh_scaling = (
            self._scaling_received is not None
            and time.monotonic() - self._scaling_received < 0.5
        )
        if scaled and self.require_extruder and not fresh_scaling:
            self._request_action_cancel("speed scaling feedback missing/stale")
            return
        try:
            elapsed_s = self._phase.sample(
                stamp, raw_time, desired, self._scaling if scaled else 1.0
            )
        except ValueError as exc:
            self._request_action_cancel(str(exc))
            return
        self._progress = elapsed_s
        actual = list(getattr(getattr(feedback, "actual", None), "positions", []))
        if len(actual) == 6:
            actual = [actual[i] for i in order]
        tracking_error = (
            float(np.max(np.abs(np.asarray(actual) - np.asarray(desired))))
            if len(actual) == len(desired) == 6
            else None
        )
        self._publish_execution_sample(
            raw_desired_time=raw_time,
            controller_stamp=stamp,
            phase_rate=self._scaling if scaled else 1.0,
            desired_joints=desired,
            actual_joints=actual,
            max_joint_tracking_error_rad=tracking_error,
        )
        msg = Float32()
        msg.data = float(elapsed_s)
        self.execution_progress_pub_.publish(msg)
        now_ns = self.get_clock().now().nanoseconds
        if (
            self._action_last_log_ns is None
            or now_ns - self._action_last_log_ns >= 15_000_000_000
        ):
            self._action_last_log_ns = now_ns
            self.get_logger().info(
                "Controller feedback: desired trajectory time "
                f"{elapsed_s:.2f}/{self._action_goal_duration_sec:.2f} s "
                "(diagnostic only; no extrusion)."
            )

    def _on_controller_action_result(self, future) -> None:
        try:
            wrapped = future.result()
            status = wrapped.status
            error_code = wrapped.result.error_code
            error_text = wrapped.result.error_string
        except Exception as exc:
            status = None
            error_code = None
            error_text = str(exc)

        self._active_action_goal = None
        self._action_pending = False
        self._cancel_requested = False
        self.is_moving = False
        self.target_q = None
        self._action_target_q = None
        if (
            status == GoalStatus.STATUS_SUCCEEDED
            and error_code == FollowJointTrajectory.Result.SUCCESSFUL
        ):
            self.get_logger().info(
                "Controller confirmed AtomSlicer trajectory SUCCEEDED."
            )
            self._publish_execution_status("SUCCEEDED")
        elif status == GoalStatus.STATUS_CANCELED:
            self.get_logger().warn(
                "Controller reported AtomSlicer trajectory CANCELED."
            )
            self._publish_execution_status("CANCELED")
        else:
            self.get_logger().error(
                "Controller trajectory did not succeed: "
                f"status={status}, error_code={error_code}, detail={error_text}"
            )
            self._publish_execution_status("FAILED")

    def _cancel_action_callback(self, msg: Bool) -> None:
        if not msg.data:
            return

        if self._pending_full_print_trajectory is not None:
            self._pending_full_print_trajectory = None
            self._pending_full_print_queued_at = None
            self._publish_execution_status("CANCELED_QUEUED")
            self.get_logger().warn("Canceled queued full-print trajectory.")
            return

        self._request_action_cancel("ROS cancellation request")

    def _request_action_cancel(self, reason: str) -> None:
        if not self.use_controller_action:
            return
        if self._active_action_goal is None:
            if self._action_pending:
                self._cancel_requested = True
                self._publish_execution_status("CANCEL_PENDING_ACCEPTANCE")
            else:
                self.get_logger().warn("No active AtomSlicer action to cancel.")
            return
        if self._cancel_requested:
            return
        self._cancel_requested = True
        self._publish_execution_status("CANCEL_REQUESTED")
        self.get_logger().warn(
            f"Requesting controller trajectory cancellation: {reason}"
        )
        try:
            future = self._active_action_goal.cancel_goal_async()
            future.add_done_callback(self._on_cancel_response)
        except Exception as exc:
            self.get_logger().error(
                f"Controller cancel failed: {exc}; use pendant stop"
            )
            self._publish_execution_status("CANCEL_ERROR")

    def _on_cancel_response(self, future) -> None:
        try:
            response = future.result()
            if not response.goals_canceling:
                self.get_logger().error(
                    "Controller did not acknowledge cancel request; check robot immediately."
                )
                self._publish_execution_status("CANCEL_NOT_ACKNOWLEDGED")
        except Exception as exc:
            self.get_logger().error(f"Trajectory cancel request failed: {exc}")
            self._publish_execution_status("CANCEL_ERROR")

    # ----------------------------------------------------------------------
    # IK helpers used by the legacy Cartesian interface
    # ----------------------------------------------------------------------
    def find_q_pose(self, x, y, z, rx, ry, rz) -> Optional[np.ndarray]:
        """Solve one Cartesian target using the repository's UR10e DH model.

        Position is supplied in metres and RPY orientation in degrees, matching
        the legacy caller. The current robot state is used as the IK seed to
        favour continuity with the existing configuration.
        """
        roll = np.deg2rad(rx)
        pitch = np.deg2rad(ry)
        yaw = np.deg2rad(rz)

        desired_pose = sm.SE3(x, y, z) * sm.SE3.RPY(roll, pitch, yaw, order="zyx")

        starting_q = np.asarray(self.robot.q, dtype=float).copy()
        return self.solve_ik(desired_pose, starting_q)

    def solve_ik(
        self,
        desired_pose,
        seed_q: Optional[Sequence[float]] = None,
    ) -> Optional[np.ndarray]:
        """Solve IK through the shared UR10e kinematics implementation."""
        if seed_q is None:
            seed = np.asarray(self.robot.q, dtype=float).copy()
        else:
            seed = self._validate_joint_vector(seed_q)
            if seed is None:
                self.get_logger().error("IK rejected: invalid seed configuration.")
                return None

        result = self.kinematics.solve_ik(
            desired_pose,
            seed_q=seed,
        )

        if result.success and result.q is not None:
            return result.q

        self.get_logger().error(
            "IK solver did not return a valid UR10e solution"
            + (f": {result.reason}" if result.reason else ".")
        )
        return None

    def publish_is_moving(self):
        msg = Bool()
        msg.data = self.is_moving
        self.is_moving_pub_.publish(msg)


def main(args=None):
    from rclpy.signals import SignalHandlerOptions
    import signal

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = URcontrol()

    def interrupted(_signum, _frame):
        node.shutdown_requested = True

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)

    try:
        while rclpy.ok() and not node.shutdown_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        node.stop_and_wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
