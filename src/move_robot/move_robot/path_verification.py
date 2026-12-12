"""Sample the commanded joint cubic at the physical nozzle, without ROS."""

import numpy as np
from move_robot.trajectory_math import cubic


def verify_nozzle_path(
    robot, trajectory, initial_q, tcp_targets, tcp_to_tool, position_tolerance_m=0.0005
):
    times = np.r_[
        0.0,
        [
            p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
            for p in trajectory.points
        ],
    ]
    q = np.vstack([initial_q] + [p.positions for p in trajectory.points])
    v = np.vstack([np.zeros(6)] + [p.velocities for p in trajectory.points])
    tool_to_tcp = np.linalg.inv(tcp_to_tool)
    max_error = 0.0
    max_speed = 0.0
    min_z = float("inf")
    for end in range(1, len(q)):
        dt = times[end] - times[end - 1]
        last_tip = None
        last_u = None
        for u in (0.0, 0.25, 0.5, 0.75, 1.0):
            joints = cubic(q[end - 1], q[end], v[end - 1], v[end], dt, u)
            tip = (robot.fkine(joints).A @ tool_to_tcp)[:3, 3]
            min_z = min(min_z, float(tip[2]))
            if last_tip is not None:
                max_speed = max(
                    max_speed,
                    1000 * np.linalg.norm(tip - last_tip) / (dt * (u - last_u)),
                )
            last_tip, last_u = tip, u
            # The initial joint-space approach is reported, not falsely claimed
            # to be Cartesian or collision checked.
            if end == 1:
                continue
            start, target = tcp_targets[end - 2][:3, 3], tcp_targets[end - 1][:3, 3]
            delta = target - start
            norm = float(delta @ delta)
            fraction = (
                float(np.clip((tip - start) @ delta / norm, 0, 1)) if norm else 0.0
            )
            error = float(np.linalg.norm(tip - (start + fraction * delta)))
            max_error = max(max_error, error)
            if error > position_tolerance_m:
                raise ValueError(
                    f"Interpolated nozzle path error {error*1000:.4f} mm "
                    f"at interval {end-1}, fraction {u}; limit {position_tolerance_m*1000:.3f} mm"
                )
    return dict(
        max_sampled_nozzle_path_error_mm=max_error * 1000,
        max_sampled_nozzle_speed_mm_s=float(max_speed),
        minimum_sampled_nozzle_base_z_m=min_z,
        note="Five samples per interval; approach reported; not full collision detection",
    )
