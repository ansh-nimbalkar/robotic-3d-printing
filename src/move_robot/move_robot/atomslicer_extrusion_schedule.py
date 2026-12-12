"""Offline-only extrusion report for an already-retimed AtomSlicer trajectory.

No ROS publishers, no motor commands. Reuses the original interpreter's exact
speed-dependent steps/mm calibration. Standalone prime/retract commands can be
aligned to stationary duplicate robot trajectory points; these remain strictly
PREVIEW events, not a synchronised controller or a motor playback programme.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Optional

import numpy as np

from move_robot.atomslicer_feedrates import MotionTiming
from move_robot.atomslicer_dwells import DwellPlan
from move_robot.atomslicer_job import atomic_json


# Identical to legacy GCodeInterpreter.steps_per_mm calibration.
_CALIBRATED_SPEEDS_MM_S = np.array(
    [0.91, 1.129, 2.258, 3.387, 4.516, 5.645, 6.774, 7.9, 9.032, 10.161],
    dtype=float,
)
_CALIBRATED_STEPS_PER_MM = np.array(
    [196.83, 201.30, 201.30, 212.91, 221.43, 249.52, 250.68, 288.82, 288.82, 301.95],
    dtype=float,
)


def legacy_steps_per_mm(extrusion_speed_mm_s: float) -> float:
    """Match the original interpreter, including reverse-direction behaviour."""
    if extrusion_speed_mm_s <= 0:
        return 221.43
    return float(
        np.interp(
            extrusion_speed_mm_s,
            _CALIBRATED_SPEEDS_MM_S,
            _CALIBRATED_STEPS_PER_MM,
        )
    )


def export_extrusion_schedule(
    prefix: str,
    gcode_file: str,
    motion: MotionTiming,
    trajectory_times_sec: np.ndarray,
    *,
    extrusion_scale_factor: float = 1.0,
    dwell_plan: Optional[DwellPlan] = None,
    job_id: str = "",
    steps_per_mm: float = 0.0,
) -> dict:
    """Write segment and prime/retract events aligned to one motion timeline.

    When dwell_plan is None the existing preview format is preserved and
    standalone events stay UNSCHEDULED. When dwell_plan is supplied, the
    trajectory must contain exactly one stationary duplicate for every
    standalone G-code event. Those intervals are represented in the output
    timeline, but NO physical extruder is controlled.
    """
    if not math.isfinite(steps_per_mm) or steps_per_mm < 0:
        raise ValueError("steps_per_mm must be finite and >=0 (0 uses legacy table)")
    conversion = lambda speed: steps_per_mm or legacy_steps_per_mm(speed)
    if not math.isfinite(extrusion_scale_factor) or extrusion_scale_factor <= 0.0:
        raise ValueError("extrusion_scale_factor must be positive and finite")
    times = np.asarray(trajectory_times_sec, dtype=float).reshape(-1)
    segment_e = np.asarray(motion.segment_extrusion_mm, dtype=float)
    segment_speed = np.asarray(motion.segment_feedrates_mm_s, dtype=float)
    n = len(segment_e) + 1
    if (
        not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0.0)
        or times[0] <= 0.0
    ):
        raise ValueError("Trajectory timestamps must start >0 and increase strictly")
    if np.any(segment_e < 0.0) or np.any(~np.isfinite(segment_e)):
        raise ValueError("Unexpected negative/nonfinite deposition E in motion data")
    if np.any((segment_e > 0.0) != motion.segment_is_deposition):
        raise ValueError("Deposition flags do not agree with G-code E values")

    if dwell_plan is None:
        if times.size != n:
            raise ValueError("Trajectory and G-code segment counts do not match")
        pose_indices = np.arange(n, dtype=int)
        event_spans: dict[int, list[tuple[int, int]]] = {}
        event_list = []
    else:
        pose_indices = np.asarray(dwell_plan.original_pose_indices, dtype=int)
        event_list = list(dwell_plan.dwells)
        if (
            times.size < n + len(event_list)
            or len(pose_indices) != n
            or pose_indices[0] != 0
            or np.any(np.diff(pose_indices) < 1)
            or np.any(pose_indices >= times.size)
            or len(event_list) != len(motion.extrusion_only_events)
        ):
            raise ValueError("Dwell trajectory/pose/event counts are inconsistent")
        if any(d.source != s for d, s in zip(event_list, motion.extrusion_only_events)):
            raise ValueError("Inserted dwell events do not match G-code order")
        event_spans = {}
        for d in event_list:
            if (
                d.end_trajectory_index != d.start_trajectory_index + 1
                or d.start_trajectory_index < pose_indices[d.source.after_pose_index]
                or d.end_trajectory_index >= times.size
            ):
                raise ValueError("Malformed stationary dwell index")
            event_spans.setdefault(d.source.after_pose_index, []).append(
                (d.start_trajectory_index, d.end_trajectory_index)
            )

    starts = np.asarray(
        [
            event_spans[i][-1][1] if i in event_spans else int(pose_indices[i])
            for i in range(n - 1)
        ],
        dtype=int,
    )
    ends = pose_indices[1:]
    if np.any(ends <= starts):
        raise ValueError("A deposition/travel segment overlaps an extrusion dwell")
    dt = times[ends] - times[starts]
    filament_mm_s = segment_e / dt
    steps_s = np.array(
        [
            float(v * conversion(float(v)) * extrusion_scale_factor) if v > 0 else 0.0
            for v in filament_mm_s
        ]
    )
    if not np.all(np.isfinite(steps_s)):
        raise ValueError("Nonfinite extruder speed")

    out = Path(prefix).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex
    segments_path = Path(f"{out}_{generation}_segments.csv")
    events_path = Path(f"{out}_{generation}_events.csv")
    summary_path = Path(f"{out}_summary.json")

    with segments_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "from_pose",
                "to_pose",
                "start_s",
                "end_s",
                "duration_s",
                "motion",
                "gcode_feedrate_mm_s",
                "relative_E_mm",
                "filament_mm_s",
                "legacy_steps_per_mm",
                "stepper_steps_s",
            ]
        )
        for i, (d, e, v, step_rate) in enumerate(
            zip(dt, segment_e, filament_mm_s, steps_s)
        ):
            writer.writerow(
                [
                    i,
                    i + 1,
                    f"{times[starts[i]]:.9f}",
                    f"{times[ends[i]]:.9f}",
                    f"{d:.9f}",
                    "DEPOSIT" if e > 0.0 else "TRAVEL",
                    f"{segment_speed[i]:.6f}",
                    f"{e:.9f}",
                    f"{v:.9f}",
                    f"{conversion(float(v)):.6f}" if e > 0 else "",
                    f"{step_rate:.6f}",
                ]
            )

    additional_dwell_s = 0.0
    actual_dwell_s = 0.0
    with events_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "status",
                "gcode_line",
                "after_pose_index",
                "anchor_trajectory_s",
                "kind",
                "relative_E_mm",
                "gcode_feedrate_mm_s",
                "required_stationary_dwell_s",
                "legacy_stepper_steps_s",
                "dwell_end_s",
                "actual_stationary_dwell_s",
                "planned_stepper_steps_s",
            ]
        )
        for i, event in enumerate(motion.extrusion_only_events):
            if not 0 <= event.after_pose_index < n:
                raise ValueError("Standalone extruder event anchor index out of range")
            required = abs(event.delta_e_mm) / event.feedrate_mm_s
            target_speed = math.copysign(event.feedrate_mm_s, event.delta_e_mm)
            legacy_steps_s = (
                target_speed * conversion(target_speed) * extrusion_scale_factor
            )
            additional_dwell_s += required
            anchor_index = int(pose_indices[event.after_pose_index])
            if dwell_plan is None:
                status = "UNSCHEDULED"
                start_s = float(times[anchor_index])
                end_s = ""
                actual_s = ""
                planned_speed = ""
            else:
                d = event_list[i]
                start_s = float(times[d.start_trajectory_index])
                end_s = float(times[d.end_trajectory_index])
                actual = end_s - start_s
                if actual < required - 1e-6:
                    raise ValueError("Robot stationary dwell shorter than G-code event")
                actual_dwell_s += actual
                actual_s = f"{actual:.9f}"
                real_e_speed = event.delta_e_mm / actual
                planned_speed = f"{real_e_speed * conversion(real_e_speed) * extrusion_scale_factor:.6f}"
                status = "TIMELINE_ONLY_NO_MOTOR_COMMANDS"
            writer.writerow(
                [
                    status,
                    event.line_number,
                    event.after_pose_index,
                    f"{start_s:.9f}",
                    "PRIME" if event.delta_e_mm > 0 else "RETRACT",
                    f"{event.delta_e_mm:.9f}",
                    f"{event.feedrate_mm_s:.6f}",
                    f"{required:.9f}",
                    f"{legacy_steps_s:.6f}",
                    f"{end_s:.9f}" if end_s != "" else "",
                    actual_s,
                    planned_speed,
                ]
            )

    source = Path(gcode_file).expanduser()
    summary = {
        "status": (
            "PREVIEW_ONLY_STATIONARY_DWELLS_NO_MOTOR_COMMANDS"
            if dwell_plan is not None
            else "PREVIEW_ONLY_NO_ROS_COMMANDS"
        ),
        "gcode_file": str(source.resolve()),
        "job_id": job_id,
        "generation": generation,
        "steps_per_mm": steps_per_mm,
        "segments_file": str(segments_path.resolve()),
        "events_file": str(events_path.resolve()),
        "segments_sha256": hashlib.sha256(segments_path.read_bytes()).hexdigest(),
        "events_sha256": hashlib.sha256(events_path.read_bytes()).hexdigest(),
        "gcode_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "trajectory_points": int(len(times)),
        "gcode_pose_points": n,
        "motion_segments": int(len(dt)),
        "deposition_segments": int(np.count_nonzero(segment_e > 0)),
        "travel_segments": int(np.count_nonzero(segment_e == 0)),
        "extrusion_only_events_scheduled": len(event_list),
        "extrusion_only_events_unscheduled": (
            0 if dwell_plan is not None else len(motion.extrusion_only_events)
        ),
        "additional_stationary_dwell_required_s": additional_dwell_s,
        "actual_stationary_dwell_s": actual_dwell_s,
        "printing_motion_duration_s": float(np.sum(dt)),
        "trajectory_duration_s": float(times[-1]),
        "deposition_filament_mm": float(np.sum(segment_e)),
        "peak_deposition_filament_mm_s": float(np.max(filament_mm_s)),
        "peak_deposition_stepper_steps_s": float(np.max(steps_s)),
        "extrusion_scale_factor": extrusion_scale_factor,
        "note": (
            "Schedule export issues no motor commands. The follower uses the matching "
            "trajectory job_id; physical motor calibration and deposition remain lab measurements."
        ),
    }
    # Readers use the immutable generation files named by this atomic manifest.
    atomic_json(summary_path, summary)
    # Compatibility exports for existing offline consumers, never used to arm motors.
    for path, suffix in ((segments_path, "segments"), (events_path, "events")):
        destination = Path(f"{out}_{suffix}.csv")
        temporary = destination.with_suffix(".csv.tmp")
        temporary.write_bytes(path.read_bytes())
        temporary.replace(destination)
    return summary
