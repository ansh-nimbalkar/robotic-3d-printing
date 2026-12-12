#!/usr/bin/env python3
"""Offline full-timeline regression with next-knot feedback, jitter and a pause.

Reads exported files only. Does not initialize ROS or create any publishers.
Source the workspace for message/library imports. This models commands, not flow.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from move_robot.atomslicer_extruder import AtomSlicerExtruder
from move_robot.trajectory_math import ControllerPhase, cubic
from move_robot.extrusion_follower import bounded_progress


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--joints", required=True, type=Path)
    parser.add_argument(
        "--initial-joints-deg", nargs=6, type=float, default=[5, -49, 87, -129, -90, 5]
    )
    args = parser.parse_args()
    summary = json.loads(Path(f"{args.prefix}_summary.json").read_text())
    reader = SimpleNamespace(
        prefix=args.prefix,
        job_id=summary["job_id"],
        get_logger=lambda: SimpleNamespace(info=lambda _: None),
    )
    AtomSlicerExtruder.load_schedule(reader)
    with args.joints.open() as stream:
        rows = list(csv.reader(stream))[1:]
    data = np.asarray(rows, dtype=float)
    times = np.r_[0.0, data[:, 0]]
    positions = np.vstack([np.deg2rad(args.initial_joints_deg), data[:, 1:7]])
    velocities = np.vstack([np.zeros(6), data[:, 7:13]])
    if abs(times[-1] - reader.times[-1]) > 1e-6:
        raise ValueError("Robot and schedule durations differ")
    phase = ControllerPhase(times, positions, velocities)
    engine = reader.engine
    rng = np.random.default_rng(42)
    wall = trajectory_time = last_feedback_wall = latest = peak_error = peak_speed = 0.0
    feedback_count = 0
    previous_progress = None
    while trajectory_time < times[-1]:
        dt = float(rng.uniform(0.015, 0.025))
        wall += dt
        scale = 0.0 if 7 <= wall < 8 else (0.4 if 100 <= wall < 110 else 1.0)
        trajectory_time = min(times[-1], trajectory_time + dt * scale)
        if wall - last_feedback_wall >= 0.05 or trajectory_time >= times[-1]:
            end = max(
                1,
                min(
                    len(times) - 1,
                    int(np.searchsorted(times, trajectory_time, side="right")),
                ),
            )
            duration = times[end] - times[end - 1]
            fraction = (trajectory_time - times[end - 1]) / duration
            desired = cubic(
                positions[end - 1],
                positions[end],
                velocities[end - 1],
                velocities[end],
                duration,
                fraction,
            )
            latest = phase.sample(wall, 0.0 if end == 1 else times[end], desired, scale)
            last_feedback_wall = wall
            feedback_count += 1
        progress = bounded_progress(
            latest, wall - last_feedback_wall, scale, reader.times, previous_progress
        )
        previous_progress = progress
        speed = engine.update(progress, wall, scale)
        peak_error = max(peak_error, abs(engine.position(progress) - engine.commanded))
        peak_speed = max(peak_speed, abs(speed))
    engine.halt(wall)
    error = engine.commanded - engine.steps[-1]
    result = dict(
        passed=abs(error) < 10.0,
        trajectory_duration_s=float(times[-1]),
        simulated_wall_s=wall,
        feedback_samples=feedback_count,
        peak_command_tracking_error_steps=peak_error,
        final_command_error_steps=error,
        peak_speed_steps_s=peak_speed,
        evidence="Numerical replay only; no robot, motor, STEP or material measurement",
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
