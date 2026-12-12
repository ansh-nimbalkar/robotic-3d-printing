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
from move_robot.extrusion_follower import StepFollower, bounded_progress


class AtomSlicerExtruder(Node):

    def __init__(self):
        super().__init__("atomslicer_extruder")

        self.declare_parameter(
            "schedule_prefix",
            str(Path.home() / ".ros/atomslicer/ur16e_hemisphere_offline"),
        )
        self.declare_parameter("enable_motor_output", False)

        self.prefix = Path(self.get_parameter("schedule_prefix").value).expanduser()

        self.motor_enabled = bool(self.get_parameter("enable_motor_output").value)

        self.started_at = time.time()
        self.run_id = ""
        self.job_id = ""
        self.phase_rate = 1.0
        self.engine = None
        self.last_state_publish = 0.0
        self.active = False
        self.shutting_down = False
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
            self.create_publisher(Float32, "/stepper/speed", 1)
            if self.motor_enabled
            else None
        )

        status_qos = QoSProfile(depth=1)
        status_qos.reliability = ReliabilityPolicy.RELIABLE
        status_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        self.state_pub = self.create_publisher(
            String, "/ur16e/atomslicer_extruder_state", 10
        )
        self.sample_pub = self.create_publisher(
            String, "/ur16e/atomslicer_extrusion_sample", 10
        )
        self.create_subscription(
            String, "/ur16e/atomslicer_execution", self.on_execution, status_qos
        )

        # Refresh at 50 Hz, well within the firmware's 300 ms watchdog.
        self.create_timer(0.02, self.update_motor)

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

        summary = json.loads(summary_path.read_text())

        if summary.get("job_id") != self.job_id or not self.job_id:
            raise ValueError("Extrusion schedule does not match submitted trajectory")
        segment_path = Path(summary["segments_file"])
        event_path = Path(summary["events_file"])
        for path, key in (
            (segment_path, "segments_sha256"),
            (event_path, "events_sha256"),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != summary[key]:
                raise ValueError("Extrusion CSV checksum mismatch")
        gcode = Path(summary["gcode_file"])
        checksum = hashlib.sha256(gcode.read_bytes()).hexdigest()

        if checksum != summary["gcode_sha256"]:
            raise ValueError("Extrusion G-code checksum mismatch")

        if summary["extrusion_only_events_unscheduled"] != 0:
            raise ValueError("Unscheduled extrusion events remain")

        intervals = []

        with segment_path.open(newline="") as f:
            for row in csv.DictReader(f):
                intervals.append(
                    (
                        float(row["start_s"]),
                        float(row["end_s"]),
                        float(row["stepper_steps_s"]),
                    )
                )

        with event_path.open(newline="") as f:
            for row in csv.DictReader(f):
                intervals.append(
                    (
                        float(row["anchor_trajectory_s"]),
                        float(row["dwell_end_s"]),
                        float(row["planned_stepper_steps_s"]),
                    )
                )

        if len(intervals) != (
            summary["motion_segments"] + summary["extrusion_only_events_scheduled"]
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

        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid schedule duration")
        if times[-1] > duration + 1e-5:
            raise ValueError("Extrusion exceeds robot trajectory duration")

        if duration > times[-1]:
            times.append(duration)
            steps.append(steps[-1])

        self.times = times
        self.steps = steps
        self.engine = StepFollower(times, steps)

        self.get_logger().info(
            f"Schedule loaded: {len(intervals)} intervals, " f"{duration:.3f} seconds."
        )

    def steps_at(self, elapsed):
        """Signed cumulative motor steps at controller trajectory time."""

        if elapsed <= 0.0:
            return self.steps[0]

        if elapsed >= self.times[-1]:
            return self.steps[-1]

        i = bisect.bisect_right(self.times, elapsed) - 1

        fraction = (elapsed - self.times[i]) / (self.times[i + 1] - self.times[i])

        return self.steps[i] + fraction * (self.steps[i + 1] - self.steps[i])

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
        if self.engine is not None:
            self.engine.halt(time.monotonic())
            self.record_sample(self.latest_progress or 0.0, 0.0)

    def record_sample(self, progress, speed):
        self.sample_pub.publish(
            String(
                data=json.dumps(
                    dict(
                        run_id=self.run_id,
                        job_id=self.job_id,
                        progress_sec=progress,
                        scheduled_steps=self.engine.position(progress),
                        commanded_steps=self.engine.commanded,
                        speed_steps_s=speed,
                        motor_output=self.motor_enabled,
                        stamp_sec=self.get_clock().now().nanoseconds * 1e-9,
                    )
                )
            )
        )

    def report_state(self, status, reason=""):
        if (
            status == "READY"
            and self.motor_enabled
            and self.motor_pub.get_subscription_count() == 0
        ):
            return
        self.state_pub.publish(
            String(
                data=json.dumps(
                    dict(
                        run_id=self.run_id,
                        job_id=self.job_id,
                        status=status,
                        reason=reason,
                    )
                )
            )
        )

    def on_execution(self, msg):
        if self.shutting_down:
            return
        try:
            sample = json.loads(msg.data)
            run_id, job_id, status = (
                sample["run_id"],
                sample["job_id"],
                sample["status"],
            )
            if not job_id:
                return
            if (run_id, job_id) != (self.run_id, self.job_id):
                self.stop()
                self.active = self.finished = False
                self.engine = None
                self.latest_progress = None
                self.sampled_progress = None
                self.run_id, self.job_id = run_id, job_id
            if (
                status in ("PREPARING", "ACTIVE")
                and self.engine is None
                and not self.finished
            ):
                self.load_schedule()
                self.report_state("READY")
            if status != "ACTIVE":
                self.active = False
                self.stop()
                if status in (
                    "SUCCEEDED",
                    "CANCELED",
                    "FAILED",
                    "STOPPING",
                ) or status.startswith(("CANCEL", "ERROR", "REJECTED")):
                    self.finished = True
                return
            if self.finished:
                return
            age = self.get_clock().now().nanoseconds * 1e-9 - float(sample["stamp_sec"])
            if not math.isfinite(age) or age < -0.1 or age > 0.5:
                raise ValueError("Stale execution feedback")
            elapsed = float(sample["progress_sec"])
            if (
                not math.isfinite(elapsed)
                or elapsed < 0
                or elapsed > self.times[-1] + 0.5
            ):
                raise ValueError("Invalid controller progress")
            if self.motor_enabled and self.latest_progress is None and elapsed > 0.25:
                raise ValueError("Motor follower joined trajectory too late")
            if (
                self.latest_progress is not None
                and elapsed < self.latest_progress - 0.001
            ):
                raise ValueError("Controller progress moved backwards")
            if (
                not self.motor_enabled
                and self.latest_progress is None
                and elapsed > 0.25
            ):
                self.engine.commanded = self.engine.position(elapsed)
            self.phase_rate = float(sample.get("phase_rate", sample["scaling"]))
            if not math.isfinite(self.phase_rate) or not 0 <= self.phase_rate <= 1:
                raise ValueError("Invalid progress rate")
            self.latest_progress = elapsed
            self.last_feedback = time.monotonic()
            self.active = True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.abort(str(exc))

    def update_motor(self):
        if not self.active or self.latest_progress is None or self.engine is None:
            return
        now = time.monotonic()
        # Interpolate only within one recent feedback interval. Stale feedback
        # is never turned into an indefinitely advancing host clock.
        progress = bounded_progress(
            self.latest_progress,
            now - self.last_feedback,
            self.phase_rate,
            self.times,
            self.sampled_progress,
        )
        self.sampled_progress = progress
        try:
            speed = self.engine.update(progress, now, self.phase_rate)
            self.command(speed, force=True)
            if now - self.last_state_publish > 0.1:
                self.report_state("RUNNING")
                self.last_state_publish = now
            self.record_sample(progress, speed)
        except ValueError as exc:
            self.abort(str(exc))

    def check_feedback(self):
        if (
            self.active
            and self.motor_enabled
            and self.motor_pub.get_subscription_count() == 0
        ):
            self.abort("Motor subscriber disappeared")
            return
        if self.engine is not None and not self.active and not self.finished:
            self.report_state("READY")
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
        self.report_state("FAULT", reason)
        self.get_logger().error(reason)


def main(args=None):
    from rclpy.signals import SignalHandlerOptions
    import signal

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = AtomSlicerExtruder()
    shutdown_requested = False

    def interrupted(_signum, _frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)

    try:
        while rclpy.ok() and not shutdown_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        was_active = node.active
        node.shutting_down = True
        node.active = False
        node.finished = True
        node.stop()
        if was_active:
            node.report_state("FAULT", "extruder process shutdown")
        for _ in range(3):
            if rclpy.ok():
                node.stop()
                rclpy.spin_once(node, timeout_sec=0.02)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
