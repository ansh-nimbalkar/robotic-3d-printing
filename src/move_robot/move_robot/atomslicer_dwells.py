"""Pure-Python G-code stationary-event insertion for a robot trajectory.

Adds zero-motion waypoints at exactly the original G-code prime/retract anchors.
The output is *only* robot trajectory geometry/timing input; it never actuates
an extruder. Both original pose order and original joint coordinates are kept.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from move_robot.atomslicer_feedrates import ExtrusionOnlyEvent, MotionTiming

# Conservative filament speed for stationary prime/retract events.
# This changes dwell timing, not the model's geometry or deposition paths.
MAX_STANDALONE_EXTRUSION_SPEED_MM_S = 2.0

@dataclass(frozen=True)
class ScheduledDwell:
    source: ExtrusionOnlyEvent
    start_trajectory_index: int
    end_trajectory_index: int
    minimum_duration_sec: float


@dataclass(frozen=True)
class DwellPlan:
    joint_positions: np.ndarray
    tcp_transforms: list[np.ndarray]
    feedrates_mm_s: np.ndarray
    minimum_segment_durations_s: np.ndarray
    original_pose_indices: np.ndarray
    dwells: tuple[ScheduledDwell, ...]


def insert_stationary_dwells(
    q_path: np.ndarray,
    tcp_transforms: list[np.ndarray],
    motion: MotionTiming,
) -> DwellPlan:
    """Insert a duplicate joint/TCP waypoint for each M83 standalone E event.

    Event anchor i means an extrusion command after G-code pose i and before
    pose i+1. Original pose index i maps to a published JointTrajectory point
    via `original_pose_indices[i]`. The duplicate point marks the dwell end.
    The planner's timing routine must enforce `minimum_segment_durations_s`
    and retime the neighbours with zero joint velocity at every dwell boundary.
    """
    q = np.asarray(q_path, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or q.shape[0] < 2:
        raise ValueError("Expected at least two six-joint path positions")
    if not np.all(np.isfinite(q)):
        raise ValueError("Joint path contains nonfinite positions")
    if len(tcp_transforms) != q.shape[0]:
        raise ValueError("TCP transform count and joint path differ")
    if len(motion.segment_feedrates_mm_s) != q.shape[0] - 1:
        raise ValueError("G-code feedrates and joint path differ")

    events_by_pose: dict[int, list[ExtrusionOnlyEvent]] = {}
    for e in motion.extrusion_only_events:
        if not 0 <= e.after_pose_index < len(q):
            raise ValueError("Standalone event anchor outside joint path")
        if not (math.isfinite(e.delta_e_mm) and e.delta_e_mm != 0.0
                and math.isfinite(e.feedrate_mm_s) and e.feedrate_mm_s > 0.0):
            raise ValueError("Invalid standalone extrusion event")
        events_by_pose.setdefault(e.after_pose_index, []).append(e)

    positions: list[np.ndarray] = []
    transforms: list[np.ndarray] = []
    speeds: list[float] = []
    floors: list[float] = []
    indices: list[int] = []
    dwells: list[ScheduledDwell] = []

    for i in range(q.shape[0]):
        if i > 0:
            speeds.append(float(motion.segment_feedrates_mm_s[i - 1]))
            floors.append(0.0)
        indices.append(len(positions))
        positions.append(q[i].copy())
        transforms.append(np.asarray(tcp_transforms[i], dtype=float).copy())

        for e in events_by_pose.get(i, []):
            effective_speed_mm_s = min(
                e.feedrate_mm_s,
                MAX_STANDALONE_EXTRUSION_SPEED_MM_S,
            )
            minimum_sec = abs(e.delta_e_mm) / effective_speed_mm_s
            if not math.isfinite(minimum_sec) or minimum_sec <= 0.0:
                raise ValueError("Nonpositive/nonfinite extrusion-only dwell")
            start_idx = len(positions) - 1
            speeds.append(effective_speed_mm_s)  # no Cartesian motion in this segment
            floors.append(minimum_sec)
            positions.append(q[i].copy())
            transforms.append(np.asarray(tcp_transforms[i], dtype=float).copy())
            dwells.append(ScheduledDwell(e, start_idx, len(positions) - 1, minimum_sec))

    expanded = np.stack(positions)
    if len(speeds) != len(expanded) - 1:
        raise RuntimeError("Dwell construction produced inconsistent segment counts")
    return DwellPlan(
        joint_positions=expanded,
        tcp_transforms=transforms,
        feedrates_mm_s=np.asarray(speeds, dtype=float),
        minimum_segment_durations_s=np.asarray(floors, dtype=float),
        original_pose_indices=np.asarray(indices, dtype=int),
        dwells=tuple(dwells),
    )
