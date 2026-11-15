#!/usr/bin/env python3
"""Convert AtomSlicer's annotated 3-axis G-code to AxisForge-style XYZ E ABC F.

PREVIEW / DRY-RUN ONLY: The output is NOT commissioned for physical printing.

Input examples:
  G1 X150.0 Y146.5 Z5.0 E0.0125 F600 ; (0.3, 0, 0.953939)
  G1 E-2.0 F2700 ; retract

Output example (assuming fixed-axis XYZ / ROS RPY orientation semantics):
  G1 X150.0 Y146.5 Z5.0 E0.0125 A... B... C... F600

Important assumptions:
  * Raw G-code uses G90 (absolute XYZ) and M83 (relative extrusion) for
    the annotated path. The converter preserves E values and XYZ locations.
  * A/B/C are absolute angles in degrees, using R = Rz(C) Ry(B) Rx(A).
    This order is NOT established by the Klipper-AxisForge-Bridge README;
    confirm it against the owner's rotary-axes-abc fork before hardware use.
  * The local tool +Z axis is aligned with AtomSlicer's normal. TCP/nozzle
    axis/sign, any 180-degree tool offset, bed transform, and work offsets
    are NOT applied here.
  * All startup/shutdown G-code is omitted. Only annotated path waypoints
    and stationary extrusion/retraction commands inside the path are output.
  * This script doesn't implement Klipper-to-robot time synchronisation.

Use --mode full to match the thesis ROS 2 orientation construction (normal
plus path tangent). Use --mode tilt to align +Z with the normal and set C=0,
which does not preserve the thesis tool's twist around the nozzle axis.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import asin, atan2, cos, degrees, hypot, isfinite, pi, radians, sin, sqrt
from pathlib import Path
import re
import sys
from typing import Union

FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
NORMAL_RE = re.compile(rf"^\s*\(\s*({FLOAT})\s*,\s*({FLOAT})\s*,\s*({FLOAT})\s*\)")
FIELD_RE = re.compile(rf"^([XYZEF])({FLOAT})$", flags=re.IGNORECASE)

Vector = tuple[float, float, float]
Matrix = tuple[Vector, Vector, Vector]


@dataclass(frozen=True)
class Waypoint:
    line: int
    xyz: Vector
    xyz_raw: tuple[str, str, str]
    e_raw: str
    f_raw: str
    normal: Vector


@dataclass(frozen=True)
class ExtruderOnly:
    line: int
    e_raw: str
    f_raw: str


Event = Union[Waypoint, ExtruderOnly]


def norm(v: Vector) -> float:
    return sqrt(sum(x * x for x in v))


def normalized(v: Vector) -> Vector:
    m = norm(v)
    if m < 1e-10 or not isfinite(m):
        raise ValueError("Invalid or zero-length normal/tangent")
    return (v[0] / m, v[1] / m, v[2] / m)


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def cross(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def sub(a: Vector, b: Vector) -> Vector:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def project_orthogonal(a: Vector, z: Vector) -> Vector:
    scale = dot(a, z)
    return (a[0] - scale * z[0],
            a[1] - scale * z[1],
            a[2] - scale * z[2])


def basis_from_path_normal(normal: Vector, tangent: Vector,
                           previous_x: Vector | None) -> Matrix:
    """Match the ROS path-node's orthonormal TCP basis: Z=N, X=tangent⊥N.

    Previous X and deterministic world axes are only used in degenerate cases
    where the available tangent is parallel to the normal or zero.
    """
    z = normalized(normal)
    x = project_orthogonal(tangent, z)
    if norm(x) < 1e-9 and previous_x is not None:
        x = project_orthogonal(previous_x, z)
    if norm(x) < 1e-9:
        candidate = min(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                         (0.0, 0.0, 1.0)), key=lambda v: abs(dot(v, z)))
        x = project_orthogonal(candidate, z)
    x = normalized(x)
    y = normalized(cross(z, x))
    # Matrix columns are local X, Y, Z axes expressed in the print frame.
    return ((x[0], y[0], z[0]), (x[1], y[1], z[1]),
            (x[2], y[2], z[2]))


def matrix_to_xyz_fixed_rpy(r: Matrix) -> tuple[float, float, float]:
    """Extract A/B/C in radians, assuming Rz(C)*Ry(B)*Rx(A)."""
    b = asin(max(-1.0, min(1.0, -r[2][0])))
    if abs(cos(b)) < 1e-8:
        # Gimbal singularity: A and C are not separately determined.
        a = 0.0
        c = atan2(-r[0][1], r[1][1])
    else:
        a = atan2(r[2][1], r[2][2])
        c = atan2(r[1][0], r[0][0])
    return a, b, c


def xyz_fixed_rpy_to_normal(a: float, b: float, c: float) -> Vector:
    """Local +Z direction under the assumed composition Rz(C)*Ry(B)*Rx(A)."""
    ca, sa = cos(a), sin(a)
    cb, sb = cos(b), sin(b)
    cc, sc = cos(c), sin(c)
    return (cc * sb * ca + sc * sa,
            sc * sb * ca - cc * sa,
            cb * ca)


def unwrap_degrees(angle: float, previous: float) -> float:
    while angle - previous > 180.0:
        angle -= 360.0
    while angle - previous < -180.0:
        angle += 360.0
    return angle


def parse_gcode(source: Path) -> tuple[list[Event], int, int]:
    """Extract only annotated toolpath moves and interior stationary E moves.

    Raise on unexpected unannotated motion inside the toolpath, rather than
    silently dropping machine motion that affects the printed geometry.
    """
    text = source.read_text(encoding="utf-8-sig")
    records: list[tuple[str, int, object]] = []
    xyz_absolute = True  # default, but require explicit G90 before path
    extruder_relative = False  # require M83 before path
    saw_g90 = False
    saw_m83 = False
    feed_raw: str | None = None
    for lineno, whole in enumerate(text.splitlines(), start=1):
        code, _, comment = whole.partition(';')
        tokens = code.strip().split()
        if not tokens:
            continue
        op = tokens[0].upper()
        if op == 'G90':
            xyz_absolute = True
            saw_g90 = True
        elif op == 'G91':
            xyz_absolute = False
        elif op == 'M83':
            extruder_relative = True
            saw_m83 = True
        elif op == 'M82':
            extruder_relative = False
        if op in ('G0', 'G00', 'G1', 'G01'):
            fields: dict[str, str] = {}
            for token in tokens[1:]:
                m = FIELD_RE.fullmatch(token)
                if m:
                    key = m.group(1).upper()
                    if key in fields:
                        raise ValueError(f'Line {lineno}: duplicate {key} field')
                    value = float(m.group(2))
                    if not isfinite(value):
                        raise ValueError(f'Line {lineno}: non-finite {key}')
                    fields[key] = m.group(2)
            if 'F' in fields:
                feed_raw = fields['F']
            normal_match = NORMAL_RE.match(comment)
            if normal_match:
                if op not in ('G1', 'G01'):
                    raise ValueError(f'Line {lineno}: annotated G0 unsupported')
                if not xyz_absolute or not saw_g90 or not extruder_relative or not saw_m83:
                    raise ValueError(f'Line {lineno}: expected explicit G90 and M83 active')
                missing = set('XYZE') - set(fields)
                if missing or feed_raw is None:
                    raise ValueError(f'Line {lineno}: missing fields {sorted(missing)}, or F unset')
                n = normalized(tuple(float(x) for x in normal_match.groups()))
                wp = Waypoint(lineno,
                              (float(fields['X']), float(fields['Y']), float(fields['Z'])),
                              (fields['X'], fields['Y'], fields['Z']),
                              fields['E'], feed_raw, n)
                records.append(('waypoint', lineno, wp))
            elif 'E' in fields and not any(k in fields for k in 'XYZ'):
                if feed_raw is None:
                    raise ValueError(f'Line {lineno}: extruder command without feedrate')
                records.append(('extruder', lineno,
                                ExtruderOnly(lineno, fields['E'], feed_raw)))
            elif any(k in fields for k in 'XYZ'):
                # Startup/finish XYZ moves are intentionally dropped; but if
                # these appear between actual waypoints conversion must fail.
                records.append(('unannotated_xyz', lineno, whole.strip()))
        elif op in ('G90', 'G91', 'M82', 'M83', 'G92'):
            records.append(('mode', lineno, whole.strip()))
        elif op.startswith('G') or op.startswith('M'):
            records.append(('other', lineno, whole.strip()))
    waypoint_indices = [i for i, x in enumerate(records) if x[0] == 'waypoint']
    if not waypoint_indices:
        raise ValueError('No AtomSlicer annotated waypoints found (G1 ... ; (Nx, Ny, Nz))')
    start, end = waypoint_indices[0], waypoint_indices[-1]
    events: list[Event] = []
    for kind, lineno, payload in records[start:end + 1]:
        if kind == 'waypoint' or kind == 'extruder':
            events.append(payload)  # type: ignore[arg-type]
        elif kind == 'unannotated_xyz':
            raise ValueError(f'Line {lineno}: unannotated XYZ move inside toolpath: {payload}')
        elif kind == 'mode':
            if str(payload).split()[0].upper() in ('G91', 'M82', 'G92'):
                raise ValueError(f'Line {lineno}: XYZ/E modal change inside path: {payload}')
        # Other M/G commands are intentionally excluded for preview; inspect
        # source for heaters, fan settings, G4 dwells, or other process commands.
    return events, sum(isinstance(x, Waypoint) for x in events), sum(isinstance(x, ExtruderOnly) for x in events)


def compute_orientations(waypoints: list[Waypoint], mode: str,
                         unwrap: bool) -> tuple[list[tuple[float, float, float]],
                                                float, float, float]:
    rotations: list[tuple[float, float, float]] = []
    previous_x: Vector | None = None
    previous_angles: tuple[float, float, float] | None = None
    max_delta = 0.0
    max_normal_error_deg = 0.0
    max_angle_magnitude = 0.0

    for i, wp in enumerate(waypoints):
        if mode == 'full':
            if i > 0:
                tangent = sub(wp.xyz, waypoints[i - 1].xyz)
            elif len(waypoints) > 1:
                tangent = sub(waypoints[1].xyz, wp.xyz)
            else:
                tangent = (1.0, 0.0, 0.0)
            r = basis_from_path_normal(wp.normal, tangent, previous_x)
            previous_x = (r[0][0], r[1][0], r[2][0])
            a, b, c = map(degrees, matrix_to_xyz_fixed_rpy(r))
        else:
            # Rz(0) * Ry(B) * Rx(A) applied to the local +Z axis = normal.
            # Valid and stable for normals with positive Z away from ±Y poles,
            # as expected for the supplied hemisphere.
            nx, ny, nz = wp.normal
            if abs(ny) > 1.0 - 1e-6:
                raise ValueError(f'Line {wp.line}: normal too close to +/-Y for tilt mode')
            a = degrees(asin(-ny))
            b = degrees(atan2(nx, nz))
            c = 0.0
        if previous_angles is not None:
            if unwrap:
                a = unwrap_degrees(a, previous_angles[0])
                b = unwrap_degrees(b, previous_angles[1])
                c = unwrap_degrees(c, previous_angles[2])
            max_delta = max(max_delta, *(abs(v - p) for v, p in
                                       zip((a, b, c), previous_angles)))
        previous_angles = (a, b, c)
        max_angle_magnitude = max(max_angle_magnitude, abs(a), abs(b), abs(c))
        reproduced = normalized(xyz_fixed_rpy_to_normal(radians(a), radians(b), radians(c)))
        # Robust acos via half-angle cross/dot for small angular errors.
        err = degrees(atan2(norm(cross(reproduced, wp.normal)),
                             dot(reproduced, wp.normal)))
        max_normal_error_deg = max(max_normal_error_deg, err)
        rotations.append((a, b, c))
    if max_normal_error_deg > 1e-4:
        raise ValueError(f'Orientation round-trip error {max_normal_error_deg:.6g} deg')
    return rotations, max_delta, max_normal_error_deg, max_angle_magnitude


def convert(source: Path, dest: Path, mode: str, unwrap: bool, stationary_style: str) -> None:
    if source.resolve() == dest.resolve():
        raise ValueError('Input and output paths must differ; original G-code is never overwritten')
    events, count, stationary = parse_gcode(source)
    wps = [ev for ev in events if isinstance(ev, Waypoint)]
    orientations, max_delta, max_error, max_abs = compute_orientations(wps, mode, unwrap)
    pos_iter = iter(zip(wps, orientations))
    last_pose_fields: tuple[str, str, str, float, float, float] | None = None
    out: list[str] = [
        '; GENERATED FOR AXISFORGE DRY-RUN/PREFLIGHT ONLY — NOT COMMISSIONED',
        f'; Source: {source.name}',
        f'; Rotation assumption: A/B/C fixed-axis XYZ, R=Rz(C)*Ry(B)*Rx(A)',
        '; Tool local +Z points along AtomSlicer normal; no tool offsets applied',
        '; Original startup/shutdown/purge/heater commands intentionally omitted',
        '; Coordinates are raw AtomSlicer XY/Z (mm), NOT positioned on the machine',
        'G90 ; absolute XYZ',
        'M83 ; relative filament E',
    ]
    for event in events:
        if isinstance(event, Waypoint):
            wp, (a, b, c) = next(pos_iter)
            assert event is wp
            x, y, z = wp.xyz_raw
            last_pose_fields = (x, y, z, a, b, c)
            out.append(f'G1 X{x} Y{y} Z{z} E{wp.e_raw} A{a:.6f} B{b:.6f} C{c:.6f} F{wp.f_raw}')
        else:
            # Preserve intermediate retracts/primes. Native E-only is closest
            # to Klipper semantics; expanded repeats the current pose to meet
            # a strict AxisForge parser's XYZ/E/ABC/F syntax. Both need testing.
            if stationary_style == 'expanded':
                if last_pose_fields is None:
                    raise ValueError(f'Line {event.line}: extruder-only event precedes first pose')
                x, y, z, a, b, c = last_pose_fields
                out.append(f'G1 X{x} Y{y} Z{z} E{event.e_raw} A{a:.6f} B{b:.6f} C{c:.6f} F{event.f_raw} ; stationary')
            else:
                out.append(f'G1 E{event.e_raw} F{event.f_raw} ; stationary retract/prime')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text('\n'.join(out) + '\n', encoding='utf-8')
    print(f'Generated: {dest}')
    print(f'Annotated G1 waypoints: {count}; interior E-only commands: {stationary}')
    print(f'Orientation mode: {mode}; unwrap angles: {unwrap}; stationary style: {stationary_style}')
    print(f'Max normal reconstruction error: {max_error:.8f} deg')
    print(f'Max absolute ABC value: {max_abs:.3f} deg')
    print(f'Largest adjacent individual ABC change: {max_delta:.3f} deg')
    print('Original XYZ/E/F on annotated moves are preserved exactly.')
    if max_delta > 25.0:
        print('WARNING: Large ABC step(s). Inspect continuity and toolpath before dry-run.', file=sys.stderr)
    if max_abs > 180.0:
        print('WARNING: ABC exceeds +/-180 deg after unwrapping. Confirm AxisForge accepts this.', file=sys.stderr)
    if stationary:
        print('NOTE: Stationary extrusion is retained; confirm bridge behavior and timing.')
    print('SAFETY: NOT ready for physical printing. Verify rotation composition, tool axis/offset,')
    print('        XYZ print origin, angle limits, collision clearance, Klipper extrusion, and timing.')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', type=Path, help='original AtomSlicer hemisphere.gcode')
    ap.add_argument('output', type=Path, help='new G-code path; must differ from input')
    ap.add_argument('--mode', choices=('full', 'tilt'), default='full',
                    help='full=ROS tangent-based TCP orientation; tilt=normal direction only (C=0)')
    ap.add_argument('--stationary-style', choices=('native', 'expanded'), default='native',
                    help='native=G1 E... F... for retract/prime; expanded=repeated XYZ/E/ABC/F poses')
    ap.add_argument('--no-unwrap', action='store_true',
                    help='leave ABC in principal [-180,180] ranges (may cause discontinuities)')
    args = ap.parse_args()
    try:
        convert(args.input, args.output, args.mode, not args.no_unwrap, args.stationary_style)
        return 0
    except (OSError, ValueError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
