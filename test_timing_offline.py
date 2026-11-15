"""Offline regression tests for AtomSlicer feedrate alignment and spline retiming.

Run with system Python; ROS 2 is not required. Does not publish robot commands.
"""
import ast
from pathlib import Path
import sys
import math
from dataclasses import dataclass

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "move_robot"))
from move_robot.atomslicer_feedrates import load_motion_timing
from move_robot.atomslicer_dwells import insert_stationary_dwells
from move_robot.atomslicer_extrusion_schedule import (
    export_extrusion_schedule, legacy_steps_per_mm,
)
import csv
import json
import tempfile


def verify_feedrates():
    path = ROOT / "generated" / "atomslicer" / "hemisphere.gcode"
    # Construct the reference PoseArray positions using the same bridge
    # bottom-centre convention; its actual message is checked at runtime.
    import re
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith('G1 ') or '; (' not in line:
            continue
        clean = line.split(';', 1)[0]
        values = dict(re.findall(r"\b([XYZEF])([-+]?\d+(?:\.\d+)?)", clean))
        rows.append([float(values[key]) for key in 'XYZ'])
    coords = np.asarray(rows, dtype=float)
    origin = np.array([(coords[:, 0].min() + coords[:, 0].max()) / 2,
                       (coords[:, 1].min() + coords[:, 1].max()) / 2,
                       coords[:, 2].min()])
    poses = (coords - origin) * .001
    result = load_motion_timing(str(path), poses)
    assert len(result.segment_feedrates_mm_s) == 16076
    assert result.deposition_waypoints == 16044
    assert result.travel_waypoints == 32
    from collections import Counter
    values = Counter(round(v, 5) for v in result.segment_feedrates_mm_s)
    assert values == {10.0:16044, 50.0:32}, values
    assert bool(result.segment_is_deposition[0])
    assert result.segment_feedrates_mm_s[0] == 10.0
    assert np.linalg.norm(poses[1] - poses[0]) > 0.0001
    # The parser must reject the OLD deposition-only-start path.
    try:
        load_motion_timing(str(path), poses[1:])
    except ValueError:
        pass
    else:
        raise AssertionError('Missing first positioning pose was not rejected')
    assert result.max_alignment_error_m < 1e-9
    try:
        changed = poses.copy()
        changed[20, 0] += .0005
        load_motion_timing(str(path), changed)
    except ValueError:
        pass
    else:
        raise AssertionError('Misaligned G-code was not rejected')
    print('PASS: 16077 poses / 16076 segment feedrates / first deposition segment retained')
    print('PASS: mismatched G-code and PoseArray rejected before IK')


# Extract real planner timing implementation without importing ROS packages.
# This exercises exactly the algorithm committed in the patch.
@dataclass
class TrajectoryTimingResult:
    trajectory: object
    total_time_sec: float
    effective_print_speed_mm_s: float
    approach_duration_sec: float
    min_print_segment_duration_sec: float
    max_print_segment_duration_sec: float
    max_cartesian_speed_mm_s: float
    max_joint_velocity_rad_s: np.ndarray
    max_joint_acceleration_rad_s2: np.ndarray
    retiming_iterations: int
    retimed_segment_count: int
    max_local_time_scale: float
    max_joint_accel_limit_ratio: float
    feedrate_mode: str
    min_segment_speed_target_mm_s: float
    max_segment_speed_target_mm_s: float

class JointTrajectoryPoint:
    def __init__(self):
        self.positions = []
        self.velocities = []
        self.time_from_start = type('D', (), {'sec': 0, 'nanosec': 0})()
class JointTrajectory:
    def __init__(self):
        self.joint_names = []
        self.points = []

class Logger:
    def warn(self, msg):
        print('WARN', msg)


def get_offline_planner():
    src = (ROOT / "src" / "move_robot" / "move_robot" / "atomslicer_trajectory.py").read_text()
    parsed = ast.parse(src)
    cls = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "AtomSlicerTrajectory")
    selected = []
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
            "_set_ros_duration", "_compute_monotone_knot_velocities", "_cubic_hermite_segment_peak_limits", "_build_timed_joint_trajectory"
        }:
            selected.append(node)
    assert len(selected) == 4
    # Strip annotations and decorator classmethod references remain valid.
    test_cls = ast.ClassDef(name="TimingOnly", bases=[], keywords=[], body=selected, decorator_list=[])
    mod = ast.fix_missing_locations(ast.Module(body=[test_cls], type_ignores=[]))
    namespace = {
        "math": math, "np": np, "JOINT_NAMES": ["j"+str(i) for i in range(6)],
        "JointTrajectory": JointTrajectory, "JointTrajectoryPoint": JointTrajectoryPoint,
        "MAX_ROS_DURATION_SECONDS": 2**31-1, "TrajectoryTimingResult": TrajectoryTimingResult,
        "Optional": __import__('typing').Optional,
    }
    exec(compile(mod, '<actual timing methods>', 'exec'), namespace)
    p = namespace['TimingOnly']()
    p.print_speed_mm_s = 20.0
    p.print_speed_multiplier = 1.0
    p.robot_cartesian_speed_limit_mm_s = 100.0
    p.approach_duration_sec = 5.0
    p.min_segment_duration_sec = .002
    p.joint_velocity_limits_rad_s = np.array([2,2,3,3,3,3], dtype=float)
    p.joint_velocity_safety_factor = .8
    p.joint_acceleration_limits_rad_s2 = np.array([1,1,1.5,2,2,2], dtype=float)
    p.joint_acceleration_safety_factor = .8
    p.retiming_max_iterations = 20
    p.retiming_margin = 1.02
    p.get_logger = lambda: Logger()
    return p


def verify_timing():
    p = get_offline_planner()
    # Including a fairly sharp joint change and an inter-pose travel segment.
    q = np.zeros((120, 6), dtype=float)
    q[:, 0] = .1*np.sin(np.linspace(0, 4*np.pi,120))
    q[:, 1] = .05*np.sin(np.linspace(0, 4*np.pi,120) + .1)
    q[:, 4] = .1*np.sin(np.linspace(0, 4*np.pi,120) + .3)
    q[60:, 4] += .15
    tcp_xyz = np.cumsum(np.full((120,3), [.0003,0,0]),axis=0)
    tcp = [np.eye(4) for _ in range(len(q))]
    for mat, xyz in zip(tcp,tcp_xyz): mat[:3,3]=xyz
    speeds = np.full(119,10.0)
    speeds[60] = 50.0
    result = p._build_timed_joint_trajectory(np.zeros(6),list(q),tcp,speeds)
    print('PASS: timings generated, total=',round(result.total_time_sec,3),'retiming iterations=',result.retiming_iterations)
    assert len(result.trajectory.points) == 120
    assert result.max_joint_accel_limit_ratio <= 1+1e-6
    assert result.retimed_segment_count > 0
    assert result.max_cartesian_speed_mm_s <= 50.0
    assert result.min_segment_speed_target_mm_s == 10.0
    assert result.max_segment_speed_target_mm_s == 50.0
    times = np.array([t.time_from_start.sec+t.time_from_start.nanosec*1e-9 for t in result.trajectory.points])
    assert np.all(np.diff(times)>0)
    print('PASS: real cubic spline timing methods strictly enforce acceleration and velocity')




def verify_full_size_timing():
    """Stress the retimer at the exact hemisphere executable pose count."""
    p = get_offline_planner()
    n = 16077
    phase = np.linspace(0.0, 62.0 * np.pi, n)
    q = np.zeros((n, 6))
    q[:, 0] = .3 * np.sin(phase / 7)
    q[:, 1] = .1 * np.sin(phase / 8)
    q[:, 2] = .05 * np.cos(phase / 3)
    q[:, 3] = .09 * np.sin(phase / 8)
    q[:, 4] = .12 * np.sin(phase / 7)
    q[:, 5] = .15 * np.sin(phase / 9)
    q[6000:, 4] += .16  # sharp but still solvable joint change
    xyz = np.zeros((n, 3))
    xyz[:, 0] = .003 * np.cos(phase)
    xyz[:, 1] = .003 * np.sin(phase)
    xyz[:, 2] = np.linspace(0.0, .01, n)
    poses = [np.eye(4) for _ in range(n)]
    for pose, position in zip(poses, xyz):
        pose[:3, 3] = position
    speeds = np.full(n - 1, 10.0)
    speeds[1000] = speeds[7000] = 50.0
    result = p._build_timed_joint_trajectory(np.zeros(6), list(q), poses, speeds)
    assert len(result.trajectory.points) == n
    assert result.max_joint_accel_limit_ratio <= 1.0 + 1e-6
    assert np.all(result.max_joint_velocity_rad_s <= p.joint_velocity_limits_rad_s * .8 * (1+1e-6))
    print('PASS: 16,077-point cubic timing stress test meets both joint limits')

def verify_extrusion_preview():
    path = ROOT / "generated" / "atomslicer" / "hemisphere.gcode"
    import re
    coords = []
    for line in path.read_text().splitlines():
        if line.startswith('G1 ') and '; (' in line:
            fields = dict(re.findall(r"\b([XYZEF])([-+]?\d+(?:\.\d+)?)", line.split(';')[0]))
            coords.append([float(fields[k]) for k in 'XYZ'])
    coords = np.asarray(coords)
    origin = np.array([(coords[:,0].min()+coords[:,0].max())/2,
                       (coords[:,1].min()+coords[:,1].max())/2, coords[:,2].min()])
    motion = load_motion_timing(str(path), (coords-origin)*.001)
    assert len(motion.extrusion_only_events) == 4
    assert [(e.after_pose_index, e.delta_e_mm) for e in motion.extrusion_only_events] == [
        (0,2.0),(8990,-2.0),(8995,2.0),(16075,-2.0)
    ]
    assert motion.segment_extrusion_mm[0] == 0.023374
    assert math.isclose(legacy_steps_per_mm(-1.0), 221.43)
    assert math.isclose(legacy_steps_per_mm(4.516), 221.43)
    assert math.isclose(legacy_steps_per_mm(20.0), 301.95)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / 'review')
        times = np.linspace(5.0, 1700.0, len(coords))
        result = export_extrusion_schedule(prefix, str(path), motion, times)
        assert result['trajectory_points'] == 16077
        assert result['deposition_segments'] == 16044
        assert result['travel_segments'] == 32
        assert result['extrusion_only_events_unscheduled'] == 4
        assert result['additional_stationary_dwell_required_s'] > 0
        with open(prefix + '_segments.csv') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 16076
        assert rows[0]['motion'] == 'DEPOSIT'
        assert rows[0]['relative_E_mm'] == '0.023374000'
        assert sum(r['motion'] == 'TRAVEL' for r in rows) == 32
        assert all(float(r['stepper_steps_s']) == 0 for r in rows if r['motion'] == 'TRAVEL')
        with open(prefix + '_events.csv') as f:
            events = list(csv.DictReader(f))
        assert len(events) == 4
        assert all(row['status'] == 'UNSCHEDULED' for row in events)
        # Mismatched trajectory timestamps must fail, not create a schedule.
        try:
            export_extrusion_schedule(prefix, str(path), motion, times[:-1])
        except ValueError:
            pass
        else:
            raise AssertionError('Missing trajectory point was not rejected')
    print('PASS: extrusion-only primes/retracts preserved as UNSCHEDULED, with exact legacy stepper calibration')
    print('PASS: 16,076 retimed segment preview rows, travel OFF, no ROS/motor commands')



def verify_stationary_dwell_timeline():
    """The complete 16,077-pose case, with four G-code stationary events."""
    path = ROOT / "generated" / "atomslicer" / "hemisphere.gcode"
    import re
    xyz = []
    for line in path.read_text().splitlines():
        if line.startswith('G1 ') and '; (' in line:
            fields = dict(re.findall(r"\b([XYZEF])([-+]?\d+(?:\.\d+)?)", line.split(';')[0]))
            xyz.append([float(fields[k]) for k in 'XYZ'])
    xyz = np.asarray(xyz)
    origin = np.array([(xyz[:, 0].min() + xyz[:, 0].max()) / 2,
                       (xyz[:, 1].min() + xyz[:, 1].max()) / 2,
                       xyz[:, 2].min()])
    motion = load_motion_timing(str(path), (xyz - origin) * .001)
    n = len(xyz)
    q = np.zeros((n, 6), dtype=float)
    phase = np.linspace(0, 40 * np.pi, n)
    q[:, 0] = .06 * np.sin(phase)
    q[:, 1] = .07 * np.cos(phase / 2)
    q[:, 4] = .12 * np.sin(phase / 4)
    transforms = [np.eye(4) for _ in range(n)]
    for mat, point in zip(transforms, (xyz - origin) * .001):
        mat[:3, 3] = point
    plan = insert_stationary_dwells(q, transforms, motion)
    assert plan.joint_positions.shape == (16081, 6)
    assert len(plan.dwells) == 4
    assert np.allclose(plan.joint_positions[plan.original_pose_indices], q)
    assert [(d.source.after_pose_index, d.source.delta_e_mm) for d in plan.dwells] == [
        (0, 2.0), (8990, -2.0), (8995, 2.0), (16075, -2.0)
    ]
    assert all(np.array_equal(plan.joint_positions[d.start_trajectory_index],
                              plan.joint_positions[d.end_trajectory_index]) for d in plan.dwells)
    # Four 2 mm standalone events, limited to 2 mm/s.
    assert len(plan.dwells) == 4
    assert all(
        math.isclose(d.minimum_duration_sec, 1.0, abs_tol=1e-9)
        for d in plan.dwells
    )
    assert math.isclose(
        sum(d.minimum_duration_sec for d in plan.dwells),
        4.0,
        abs_tol=1e-9,
    )
    p = get_offline_planner()
    result = p._build_timed_joint_trajectory(
        np.zeros(6), list(plan.joint_positions), plan.tcp_transforms,
        segment_feedrates_mm_s=plan.feedrates_mm_s,
        minimum_stationary_segment_durations_s=plan.minimum_segment_durations_s,
    )
    assert len(result.trajectory.points) == 16081
    assert result.max_joint_accel_limit_ratio <= 1 + 1e-6
    times = np.array([pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
                      for pt in result.trajectory.points])
    assert np.all(np.diff(times) > 0)
    for d in plan.dwells:
        a, b = result.trajectory.points[d.start_trajectory_index], result.trajectory.points[d.end_trajectory_index]
        assert max(abs(v) for v in a.velocities + b.velocities) < 1e-8
        assert times[d.end_trajectory_index] - times[d.start_trajectory_index] >= d.minimum_duration_sec - 1e-6
    with tempfile.TemporaryDirectory() as folder:
        prefix = str(Path(folder)/'dwell')
        report = export_extrusion_schedule(prefix, str(path), motion, times, dwell_plan=plan)
        assert report['trajectory_points'] == 16081
        assert report['extrusion_only_events_scheduled'] == 4
        assert report['extrusion_only_events_unscheduled'] == 0
        assert math.isclose(report['deposition_filament_mm'], 377.487763, abs_tol=1e-6)
        assert math.isclose(report['trajectory_duration_s'],
                            report['printing_motion_duration_s']
                            + report['actual_stationary_dwell_s'] + times[0], abs_tol=1e-6)
        with open(prefix + '_segments.csv') as f:
            segments = list(csv.DictReader(f))
        with open(prefix + '_events.csv') as f:
            events = list(csv.DictReader(f))
        assert len(segments) == 16076
        assert len(events) == 4
        assert all(row['status'] == 'TIMELINE_ONLY_NO_MOTOR_COMMANDS' for row in events)
        assert all(float(row['stepper_steps_s']) == 0.0 for row in segments if row['motion'] == 'TRAVEL')
        # At pose zero, the prime completes before the first deposition begins.
        assert abs(float(segments[0]['start_s']) - float(events[0]['dwell_end_s'])) < 1e-8
        # A prime/retract interval must never overlap adjacent robot motion.
        for row in events:
            before = int(row['after_pose_index'])
            if before < len(segments):
                assert float(segments[before]['start_s']) >= float(row['dwell_end_s']) - 1e-8
    print('PASS: 16081-point stationary timeline (4 dwell inserts), original poses unchanged')
    print('PASS: 4 stationary event intervals stop with zero knot velocity, cubic acceleration within limits')
    print('PASS: motion/extrusion timings aligned, 377.487763 mm deposited, NO motor commands')

if __name__ == "__main__":
    verify_feedrates()
    verify_timing()
    verify_full_size_timing()
    verify_extrusion_preview()
    verify_stationary_dwell_timeline()
