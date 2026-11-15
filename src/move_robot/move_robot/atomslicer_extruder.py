"""AtomSlicer extrusion synchronized to UR controller progress.

Reuses the original /stepper/speed Float32 interface and the
existing AtomSlicer extrusion schedule.

Motor output is disabled by default.
"""

import bisect
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import Float32, String


class AtomSlicerExtruder(Node):

    def __init__(self):
        super().__init__("atomslicer_extruder")

        self.declare_parameter(
            "schedule_prefix",
            str(Path.home() / ".ros/atomslicer/ur16e_hemisphere_offline"),
        )
        self.declare_parameter("enable_motor_output", False)

        self.prefix = Path(
            self.get_parameter("schedule_prefix").value
        ).expanduser()

        self.motor_enabled = bool(
            self.get_parameter("enable_motor_output").value
        )

        self.started_at = time.time()
        self.active = False
        self.finished = False
        # Latest progress received from the robot controller.
        self.latest_progress = None
        self.last_feedback = None

        # Previous regularly sampled controller position.
        self.sampled_progress = None
        self.sampled_at = None
        self.last_command = None
        self.last_log = 0.0

        self.times = []
        self.steps = []

        # A preview does not even create a motor publisher.
        self.motor_pub = (
            self.create_publisher(Float32, "/stepper/speed", 10)
            if self.motor_enabled else None
        )

        status_qos = QoSProfile(depth=1)
        status_qos.reliability = ReliabilityPolicy.RELIABLE
        status_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        self.create_subscription(
            String,
            "/ur16e/atomslicer_execution_status",
            self.on_status,
            status_qos,
        )

        self.create_subscription(
            Float32,
            "/ur16e/atomslicer_execution_progress_sec",
            self.on_progress,
            10,
        )

        # Sample controller progress at a stable 20 Hz.
        self.create_timer(0.05, self.update_motor)

        # Check for loss of controller feedback.
        self.create_timer(0.1, self.check_feedback)

        self.command(0.0)

        self.get_logger().info(
            "AtomSlicer extrusion follower ready. "
            f"Motor output: {'ENABLED' if self.motor_enabled else 'DISABLED'}"
        )

    def load_schedule(self):
        """Convert the existing schedule into cumulative motor steps."""

        summary_path = Path(f"{self.prefix}_summary.json")
        segment_path = Path(f"{self.prefix}_segments.csv")
        event_path = Path(f"{self.prefix}_events.csv")

        # For actual motor output, require a schedule regenerated
        # during the current execution session.
        if (
            self.motor_enabled
            and summary_path.stat().st_mtime < self.started_at
        ):
            raise ValueError("Extrusion schedule is not from this session")

        summary = json.loads(summary_path.read_text())

        gcode = Path(summary["gcode_file"])
        checksum = hashlib.sha256(gcode.read_bytes()).hexdigest()

        if checksum != summary["gcode_sha256"]:
            raise ValueError("Extrusion G-code checksum mismatch")

        if summary["extrusion_only_events_unscheduled"] != 0:
            raise ValueError("Unscheduled extrusion events remain")

        intervals = []

        with segment_path.open(newline="") as f:
            for row in csv.DictReader(f):
                intervals.append((
                    float(row["start_s"]),
                    float(row["end_s"]),
                    float(row["stepper_steps_s"]),
                ))

        with event_path.open(newline="") as f:
            for row in csv.DictReader(f):
                intervals.append((
                    float(row["anchor_trajectory_s"]),
                    float(row["dwell_end_s"]),
                    float(row["planned_stepper_steps_s"]),
                ))

        if len(intervals) != (
            summary["motion_segments"]
            + summary["extrusion_only_events_scheduled"]
        ):
            raise ValueError("Extrusion interval count mismatch")

        intervals.sort(key=lambda item: item[0])

        times = [0.0]
        steps = [0.0]

        for start, end, rate in intervals:
            if not all(math.isfinite(v) for v in (start, end, rate)):
                raise ValueError("Nonfinite extrusion schedule")

            if end <= start or start < times[-1] - 1e-6:
                raise ValueError("Invalid or overlapping extrusion intervals")

            if start > times[-1]:
                times.append(start)
                steps.append(steps[-1])

            duration = end - start

            times.append(end)
            steps.append(steps[-1] + rate * duration)

        duration = float(summary["trajectory_duration_s"])

        if times[-1] > duration + 1e-5:
            raise ValueError("Extrusion exceeds robot trajectory duration")

        if duration > times[-1]:
            times.append(duration)
            steps.append(steps[-1])

        self.times = times
        self.steps = steps

        self.get_logger().info(
            f"Schedule loaded: {len(intervals)} intervals, "
            f"{duration:.3f} seconds."
        )

    def steps_at(self, elapsed):
        """Signed cumulative motor steps at controller trajectory time."""

        if elapsed <= 0.0:
            return self.steps[0]

        if elapsed >= self.times[-1]:
            return self.steps[-1]

        i = bisect.bisect_right(self.times, elapsed) - 1

        fraction = (
            (elapsed - self.times[i])
            / (self.times[i + 1] - self.times[i])
        )

        return (
            self.steps[i]
            + fraction * (self.steps[i + 1] - self.steps[i])
        )

    def command(self, speed, force=False):
        """Publish signed stepper speed using the original ROS interface."""
        if self.motor_pub is None:
            return

        # force=True refreshes the command even when speed is unchanged.
        # The firmware can use this as a communication heartbeat.
        if force or self.last_command != speed:
            self.motor_pub.publish(Float32(data=float(speed)))
            self.last_command = speed

    def stop(self):
        self.command(0.0, force=True)

    def on_status(self, msg):
        status = msg.data

        if status == "ACTIVE":
            if self.active or self.finished:
                return

            try:
                self.load_schedule()
            except (OSError, ValueError, KeyError) as exc:
                self.get_logger().error(f"Cannot start extrusion: {exc}")
                self.finished = True
                self.stop()
                return

            self.active = True
            self.latest_progress = None
            self.sampled_progress = None
            self.sampled_at = None
            self.last_feedback = time.monotonic()
            self.last_log = 0.0
            self.get_logger().info("Controller active; extrusion following enabled.")
            return

        if self.active:
            self.active = False
            self.stop()
            self.get_logger().info(f"Extrusion stopped: {status}")

        if status in ("SUCCEEDED", "CANCELED", "FAILED"):
            self.finished = True

    def on_progress(self, msg):
        """Store controller progress; do not command the motor here."""
        if not self.active:
            return

        elapsed = float(msg.data)

        if not math.isfinite(elapsed) or elapsed < 0.0:
            self.abort("Invalid controller progress")
            return

        if elapsed > self.times[-1] + 0.5:
            self.abort("Controller progress exceeds schedule")
            return

        if (
            self.latest_progress is not None
            and elapsed < self.latest_progress - 0.001
        ):
            self.abort("Controller progress moved backwards")
            return

        # Physical motor output must observe execution from the start.
        # Preview-only mode may attach to an already running trajectory.
        if (
            self.motor_enabled
            and self.latest_progress is None
            and elapsed > 0.25
        ):
            self.abort("Motor follower joined trajectory too late")
            return

        self.latest_progress = elapsed
        self.last_feedback = time.monotonic()
    
    def update_motor(self):
        """Follow cumulative motor steps on a regular controller-clock sample."""

        if not self.active or self.latest_progress is None:
            return

        now = time.monotonic()
        progress = min(self.latest_progress, self.times[-1])

        # Establish the first sample without commanding a large
        # catch-up movement.
        if self.sampled_progress is None:
            self.sampled_progress = progress
            self.sampled_at = now
            self.stop()
            return

        wall_dt = now - self.sampled_at
        if wall_dt < 0.025:
            return

        progress_dt = progress - self.sampled_progress

        if progress_dt < -0.001:
            self.abort("Controller clock moved backwards")
            return

        # A large progress jump indicates lost feedback or delayed
        # processing. Do not feed the missed material all at once.
        if progress_dt > 2.0 * wall_dt + 0.1:
            self.abort("Controller progress jumped unexpectedly")
            return

        # Cumulative motor steps are calculated from the verified
        # AtomSlicer extrusion schedule.
        step_delta = (
            self.steps_at(progress)
            - self.steps_at(self.sampled_progress)
        )

        speed = step_delta / wall_dt

        if not math.isfinite(speed) or abs(speed) > 2000.0:
            self.abort(
                f"Invalid stepper speed: {speed:.3f} steps/s"
            )
            return

        # In preview mode command() has no motor publisher.
        # During physical execution this is refreshed at 20 Hz.
        self.command(speed, force=True)

        self.sampled_progress = progress
        self.sampled_at = now

        if now - self.last_log >= 2.0:
            self.last_log = now

            self.get_logger().info(
                f"Trajectory={progress:.2f}s, "
                f"motor={speed:+.2f} steps/s "
                f"({'COMMAND' if self.motor_enabled else 'PREVIEW'})"
            )

    def check_feedback(self):
        if (
            self.active
            and self.last_feedback is not None
            and time.monotonic() - self.last_feedback > 0.5
        ):
            self.abort("Controller feedback lost")

    def abort(self, reason):
        self.stop()
        self.active = False
        self.finished = True
        self.get_logger().error(reason)


def main(args=None):
    rclpy.init(args=args)
    node = AtomSlicerExtruder()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
