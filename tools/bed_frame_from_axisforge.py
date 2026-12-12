#!/usr/bin/env python3
"""Offline-only bed-frame analysis from AxisForge-compatible probing measurements.

AxisForge's 3x3 bed_probe records (grid_xy, nozzle_base_mm, bed_z_mm) are reused
as measurements.  Unlike a Z-only thin-plate-spline bed surface, this script
fits a *rigid 6D frame*: G-code XY -> robot controller 'base', with Z normal
estimated from the measured bed plane.  Residual bed height is a separate
problem; a rigid frame is not a substitute for surface compensation.

This utility does not move the robot or publish ROS. Exporting a transform requires
metadata identifying the robot, nozzle tip and approved physical measurements.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.gcode_bounds import read_annotated_bounds

import numpy as np
import yaml


class CalibrationError(ValueError):
    pass


def _vec(value, length, description):
    try:
        result = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{description} must be numeric") from exc
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise CalibrationError(f"{description} must be {length} finite values")
    return result


def fit_axisforge_bed(data, *, max_tilt_deg=10.0):
    """Rigid least-squares XY0 (mm) -> measured bed contacts in robot base (mm).

    Uses the actual recorded G-code XY, not grid expectations.  The paper
    correction is copied from AxisForge (vertical robot Base Z subtraction),
    not inferred along a surface normal.  This approximation must be checked
    for substantially tilted print beds.
    """
    points = data.get("points")
    if not isinstance(points, list) or len(points) < 4:
        raise CalibrationError(
            "At least four independently measured bed points required"
        )
    source, measured = [], []
    paper = float(data.get("paper_thickness_mm", 0.0))
    if not math.isfinite(paper) or not 0.0 <= paper <= 1.0:
        raise CalibrationError("Paper thickness must be between 0 and 1 mm")
    for i, point in enumerate(points):
        xy = _vec(point.get("gcode_xy", point.get("grid_xy")), 2, f"point[{i}].XY")
        xyz = _vec(point.get("nozzle_base_mm"), 3, f"point[{i}].nozzle_base_mm")
        bed_z = float(point.get("bed_z_mm", xyz[2] - paper))
        if not math.isfinite(bed_z) or abs(bed_z - (xyz[2] - paper)) > 0.25:
            raise CalibrationError(f"point[{i}]: bed_z_mm / paper thickness mismatch")
        source.append((xy[0], xy[1], 0.0))
        measured.append((xyz[0], xyz[1], bed_z))
    p = np.asarray(source, dtype=float)
    q = np.asarray(measured, dtype=float)
    if np.linalg.matrix_rank(p[:, :2] - p[:, :2].mean(axis=0), tol=0.1) != 2:
        raise CalibrationError(
            "Bed coordinates are collinear or insufficiently separated"
        )
    span = np.ptp(p[:, :2], axis=0)
    if np.any(span < 20.0):
        raise CalibrationError("Probe coverage is too small (<20 mm axis span)")
    p0, q0 = p.mean(axis=0), q.mean(axis=0)
    u, singular_values, vt = np.linalg.svd((p - p0).T @ (q - q0))
    orientation_fix = np.diag((1.0, 1.0, np.linalg.det(vt.T @ u.T)))
    rotation = vt.T @ orientation_fix @ u.T
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9):
        raise CalibrationError("Invalid rotation recovered")
    translation_mm = q0 - rotation @ p0
    predictions = p @ rotation.T + translation_mm
    residual = q - predictions
    distances = np.linalg.norm(residual, axis=1)
    vertical_errors = residual @ rotation[:, 2]
    tilt_deg = math.degrees(math.acos(np.clip(rotation[2, 2], -1.0, 1.0)))
    if tilt_deg > max_tilt_deg:
        raise CalibrationError(
            f"Estimated bed tilt {tilt_deg:.3f} deg exceeds {max_tilt_deg} deg; "
            "inspect handedness, reference frame and measurements"
        )
    return {
        "translation_m": (translation_mm / 1000.0).tolist(),
        "rotation_matrix": rotation.tolist(),
        "rotation_xyzw": _rotation_to_quaternion(rotation),
        "rms_3d_mm": float(np.sqrt(np.mean(distances**2))),
        "max_3d_mm": float(distances.max()),
        "rms_surface_mm": float(np.sqrt(np.mean(vertical_errors**2))),
        "max_surface_mm": float(np.max(np.abs(vertical_errors))),
        "bed_tilt_deg": float(tilt_deg),
        "point_count": len(points),
        "xy_span_mm": span.tolist(),
    }


def _rotation_to_quaternion(r):
    """Stable xyzw quaternion from a proper rotation matrix."""
    # Shepperd method, robust for the 180-degree cases found in robot frames.
    t = np.trace(r)
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        q = [
            (r[2, 1] - r[1, 2]) / s,
            (r[0, 2] - r[2, 0]) / s,
            (r[1, 0] - r[0, 1]) / s,
            0.25 * s,
        ]
    else:
        i = int(np.argmax(np.diag(r)))
        if i == 0:
            s = math.sqrt(max(0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) * 2
            q = [
                0.25 * s,
                (r[0, 1] + r[1, 0]) / s,
                (r[0, 2] + r[2, 0]) / s,
                (r[2, 1] - r[1, 2]) / s,
            ]
        elif i == 1:
            s = math.sqrt(max(0, 1 + r[1, 1] - r[0, 0] - r[2, 2])) * 2
            q = [
                (r[0, 1] + r[1, 0]) / s,
                0.25 * s,
                (r[1, 2] + r[2, 1]) / s,
                (r[0, 2] - r[2, 0]) / s,
            ]
        else:
            s = math.sqrt(max(0, 1 + r[2, 2] - r[0, 0] - r[1, 1])) * 2
            q = [
                (r[0, 2] + r[2, 0]) / s,
                (r[1, 2] + r[2, 1]) / s,
                0.25 * s,
                (r[1, 0] - r[0, 1]) / s,
            ]
    arr = np.asarray(q, dtype=float)
    arr /= np.linalg.norm(arr)
    if arr[3] < 0:
        arr *= -1
    return arr.tolist()


def validate_provenance(data, expected_hash):
    if data.get("robot_type", "").lower() != "ur16e":
        raise CalibrationError("Explicit robot_type: ur16e is required")
    if data.get("reference_frame") != "base":
        raise CalibrationError(
            "Measurements must explicitly use UR controller base, not base_link"
        )
    if data.get("measurement_approved") is not True:
        raise CalibrationError(
            "measurement_approved: true required after physical verification"
        )
    if data.get("nozzle_tip_verified") is not True:
        raise CalibrationError(
            "nozzle_tip_verified: true required: calibrated tool0-to-tip offset"
        )
    if not expected_hash or data.get("robot_calibration_hash") != expected_hash:
        raise CalibrationError(
            "Robot calibration hash missing or differs from expected UR16e"
        )
    if not data.get("stamp"):
        raise CalibrationError("Date/stamp missing from physical measurements")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Bed probing YAML compatible with AxisForge bed_probe.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output calibration YAML; requires approved metadata",
    )
    parser.add_argument(
        "--gcode",
        type=Path,
        help="Annotated AtomSlicer G-code; required for export to centered print_frame",
    )
    parser.add_argument(
        "--robot-calibration-hash",
        default="",
        help="Must match the physical UR16e driver calibration checksum",
    )
    args = parser.parse_args(argv)
    try:
        source = args.input.expanduser().resolve()
        raw = source.read_bytes()
        data = yaml.safe_load(raw)
        if not isinstance(data, dict):
            raise CalibrationError("Input is not a YAML mapping")
        result = fit_axisforge_bed(data)
        print("OFFLINE frame fit — does not command the robot or publish TF")
        print(
            f"Measured {result['point_count']} points; XY span {result['xy_span_mm']} mm"
        )
        print(f"Raw G-code XY0 -> robot base origin: {result['translation_m']} m")
        if args.gcode is not None:
            center_mm, waypoint_count = read_annotated_bounds(args.gcode.expanduser())
            # The bridge publishes raw G-code XYZ MINUS this bottom-centre.
            # Its physical print_frame MUST therefore include the offset.
            rotation = np.asarray(result["rotation_matrix"], dtype=float)
            origin = np.asarray(result["translation_m"]) + rotation @ (
                np.asarray(center_mm) / 1000.0
            )
            result["raw_gcode_center_xyz_mm"] = list(center_mm)
            result["annotated_waypoint_count"] = waypoint_count
            result["translation_m"] = origin.tolist()
            print(f"AtomSlicer bottom-centre XYZ (raw G-code): {center_mm} mm")
            print(f"Centered print_frame in robot base: {result['translation_m']} m")
        print(f"Quaternion xyzw: {result['rotation_xyzw']}")
        print(f"Bed tilt: {result['bed_tilt_deg']:.4f} degrees")
        print(
            f"Fit RMS / max 3D: {result['rms_3d_mm']:.4f} / {result['max_3d_mm']:.4f} mm"
        )
        print(
            f"Out-of-plane RMS / max: {result['rms_surface_mm']:.4f} / {result['max_surface_mm']:.4f} mm"
        )
        print("A rigid print_frame cannot correct remaining bed unevenness.")
        if args.output is None:
            print("ANALYSIS ONLY: no approved calibration file written")
            return 0
        if args.gcode is None:
            raise CalibrationError(
                "--gcode is REQUIRED to export an AtomSlicer print_frame"
            )
        validate_provenance(data, args.robot_calibration_hash)
        if result["max_3d_mm"] > 1.0:
            raise CalibrationError(
                "Maximum 3D residual exceeds 1.0 mm: remeasure before approval"
            )
        if result["max_surface_mm"] > 0.5:
            raise CalibrationError(
                "Bed is not planar to 0.5 mm: model surface compensation first"
            )
        output = {
            "gcode_sha256": hashlib.sha256(
                args.gcode.expanduser().read_bytes()
            ).hexdigest(),
            "description": "OFFLINE proposed transform; check against the physical bed before use",
            "parent_frame": "base",
            "child_frame": "print_frame",
            "robot_type": "ur16e",
            "robot_calibration_hash": args.robot_calibration_hash,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_path": str(source),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            **result,
        }
        output.pop("rotation_matrix", None)
        destination = args.output.expanduser().resolve()
        if destination.exists():
            raise CalibrationError(f"Output exists; refusing overwrite: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(yaml.safe_dump(output, sort_keys=False))
        print(
            f"Proposed transform written: {destination} (NOT automatically published)"
        )
        tx, ty, tz = result["translation_m"]
        qx, qy, qz, qw = result["rotation_xyzw"]
        print(
            "TF command AFTER physical frame verification (do not execute automatically):"
        )
        print(
            f"ros2 run tf2_ros static_transform_publisher --x {tx:.9f} --y {ty:.9f} "
            + f"--z {tz:.9f} --qx {qx:.12f} --qy {qy:.12f} "
            + f"--qz {qz:.12f} --qw {qw:.12f} "
            + "--frame-id base --child-frame-id print_frame"
        )
        print(
            "A separate physical-tool offset, frame handedness and collision check remain mandatory."
        )
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"BED FRAME ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
