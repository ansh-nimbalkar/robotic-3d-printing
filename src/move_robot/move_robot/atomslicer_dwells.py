"""Pure-Python G-code stationary-event insertion for a robot trajectory.

Adds zero-motion waypoints at exactly the original G-code prime/retract anchors.
The output is *only* robot trajectory geometry/timing input; it never actuates
an extruder. Both original pose order and original joint coordinates are kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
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
        if not (
            math.isfinite(e.delta_e_mm)
            and e.delta_e_mm != 0.0
            and math.isfinite(e.feedrate_mm_s)
            and e.feedrate_mm_s > 0.0
        ):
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


def refine_tool_motion(
    plan, kinematics, tcp_to_tool, max_distance_m=0.001, max_angle_rad=math.radians(2.0)
):
    """Preserve G-code/event anchors while sampling translation and tip rotation.

    Offset nozzles need intermediate IK for rotation-only records: a joint cubic
    between two valid terminal poses need not keep the physical tip stationary.
    """
    from spatialmath import SE3, UnitQuaternion

    positions = [plan.joint_positions[0].copy()]
    transforms = [plan.tcp_transforms[0].copy()]
    speeds = []
    floors = []
    mapping = [0]
    for i in range(1, len(plan.joint_positions)):
        a, b = plan.tcp_transforms[i - 1 : i + 1]
        distance = float(np.linalg.norm(b[:3, 3] - a[:3, 3]))
        angle = math.acos(
            float(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))
        )
        count = max(
            1, math.ceil(distance / max_distance_m), math.ceil(angle / max_angle_rad)
        )
        if plan.minimum_segment_durations_s[i - 1] > 0:
            count = 1
        qa, qb = UnitQuaternion(a[:3, :3]), UnitQuaternion(b[:3, :3])
        for j in range(1, count + 1):
            fraction = j / count
            tcp = np.eye(4)
            tcp[:3, 3] = (1 - fraction) * a[:3, 3] + fraction * b[:3, 3]
            tcp[:3, :3] = qa.interp(qb, fraction).R
            if j == count:
                q = plan.joint_positions[i].copy()
            else:
                result = kinematics.solve_ik(SE3(tcp @ tcp_to_tool), positions[-1])
                if not result.success:
                    raise ValueError(
                        f"Intermediate nozzle IK failed at input interval {i}"
                    )
                q = kinematics.nearest_equivalent_configuration(result.q, positions[-1])
            positions.append(q)
            transforms.append(tcp)
            speeds.append(plan.feedrates_mm_s[i - 1])
            floors.append(
                plan.minimum_segment_durations_s[i - 1] if count == 1 else 0.0
            )
        mapping.append(len(positions) - 1)
    mapping = np.asarray(mapping, dtype=int)
    dwells = tuple(
        replace(
            d,
            start_trajectory_index=int(mapping[d.start_trajectory_index]),
            end_trajectory_index=int(mapping[d.end_trajectory_index]),
        )
        for d in plan.dwells
    )
    return DwellPlan(
        np.asarray(positions),
        transforms,
        np.asarray(speeds),
        np.asarray(floors),
        mapping[plan.original_pose_indices],
        dwells,
    )
