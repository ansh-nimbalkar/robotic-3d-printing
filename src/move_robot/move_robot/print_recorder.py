"""Record execution, extrusion and joints as timestamped JSONL thesis evidence."""

import json
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class PrintRecorder(Node):
    def __init__(self):
        super().__init__("print_recorder")
        self.declare_parameter("output_file", "~/.ros/atomslicer/measurements.jsonl")
        path = Path(self.get_parameter("output_file").value).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x", buffering=1)
        self.create_subscription(
            String,
            "/ur16e/atomslicer_execution",
            lambda m: self.write("execution", json.loads(m.data)),
            10,
        )
        self.create_subscription(
            String,
            "/ur16e/atomslicer_extrusion_sample",
            lambda m: self.write("extrusion", json.loads(m.data)),
            10,
        )
        self.create_subscription(
            String,
            "/ur16e/atomslicer_extruder_state",
            lambda m: self.write("extruder_state", json.loads(m.data)),
            10,
        )
        self.create_subscription(
            JointState, "/joint_states", self.joints, qos_profile_sensor_data
        )
        self.last_joint = 0

    def write(self, kind, data):
        self.file.write(
            json.dumps(
                dict(
                    kind=kind,
                    received_sec=self.get_clock().now().nanoseconds * 1e-9,
                    data=data,
                ),
                allow_nan=False,
            )
            + "\n"
        )

    def joints(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_joint < 0.05:
            return
        self.last_joint = now
        self.write(
            "joints",
            dict(
                names=list(msg.name),
                positions=list(msg.position),
                velocities=list(msg.velocity),
                stamp_sec=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            ),
        )


def main(args=None):
    from rclpy.signals import SignalHandlerOptions
    import signal

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = PrintRecorder()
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
        node.file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
