#!/usr/bin/env python3
"""Summarize recorded software timing/tracking evidence; never connects to ROS."""
import argparse
import json
import math
from pathlib import Path
import statistics


def summarize(path):
    groups = {"execution": [], "extrusion": [], "extruder_state": [], "joints": []}
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] in groups:
                groups[row["kind"]].append(row)
    execution = [r["data"] for r in groups["execution"]]
    extrusion = [r["data"] for r in groups["extrusion"]]
    active = [r for r in execution if "controller_stamp" in r]
    gaps = [
        b["controller_stamp"] - a["controller_stamp"]
        for a, b in zip(active, active[1:])
    ]
    commands = 0.0
    for a, b in zip(extrusion, extrusion[1:]):
        commands += a["speed_steps_s"] * (b["stamp_sec"] - a["stamp_sec"])
    errors = [x["scheduled_steps"] - x["commanded_steps"] for x in extrusion]
    joint_errors = [
        x["max_joint_tracking_error_rad"]
        for x in active
        if x.get("max_joint_tracking_error_rad") is not None
    ]
    result = dict(
        evidence="Software commands/feedback only; no measured STEP pulses or deposited material",
        samples={k: len(v) for k, v in groups.items()},
        terminal_status=execution[-1]["status"] if execution else None,
        extruder_faults=[
            r["data"].get("reason", "")
            for r in groups["extruder_state"]
            if r["data"].get("status") == "FAULT"
        ],
        mean_feedback_period_s=statistics.mean(gaps) if gaps else None,
        feedback_period_std_s=statistics.pstdev(gaps) if gaps else None,
        max_feedback_gap_s=max(gaps) if gaps else None,
        max_joint_tracking_error_rad=max(joint_errors) if joint_errors else None,
        integrated_speed_commands_steps=commands,
        max_step_tracking_error=max(map(abs, errors)) if errors else None,
        max_abs_stepper_speed=max(
            (abs(x["speed_steps_s"]) for x in extrusion), default=None
        ),
        motor_output_observed=any(x["motor_output"] for x in extrusion),
        jobs=sorted(set((x.get("job_id", "") for x in execution)) - {""}),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(summarize(args.recording), indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
