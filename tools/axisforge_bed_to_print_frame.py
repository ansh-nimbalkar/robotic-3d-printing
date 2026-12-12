#!/usr/bin/env python3
"""Map the original probe's physical grid to the centered AtomSlicer frame.

Offline only. The operator must confirm that grid X/Y follow the physical bed
axes and that every saved point was touched through the stated paper thickness.
"""
import argparse
import copy
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.bed_frame_from_axisforge import (
    CalibrationError,
    fit_axisforge_bed,
    main as export_frame,
)
from tools.gcode_bounds import read_annotated_bounds


def map_probe(data, gcode, calibration_hash):
    if data.get("dry_run") is not False:
        raise CalibrationError("A real probe capture with dry_run: false is required")
    if data.get("robot_calibration_hash") != calibration_hash:
        raise CalibrationError("Probe and selected robot calibration differ")
    points = data.get("points", [])
    if len(points) != 9 or {p.get("point") for p in points} != set(range(1, 10)):
        raise CalibrationError("Record all nine distinct original probe points")
    center, _ = read_annotated_bounds(gcode)
    bed_size = data["transform"]["bed_size_mm"]
    mapped = copy.deepcopy(data)
    # Original gcode_xy is derived by inverting its assumed bed translation.
    # Use the physically verified grid labels to determine the rigid XY frame.
    for point in mapped["points"]:
        grid = point["grid_xy"]
        point["gcode_xy"] = [
            float(grid[i]) + float(center[i]) - float(bed_size[i]) / 2 for i in (0, 1)
        ]
    mapped.update(
        robot_type="ur16e",
        reference_frame="base",
        measurement_approved=True,
        nozzle_tip_verified=True,
    )
    return mapped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--gcode",
        default=ROOT / "src/move_robot/gcode/hemisphere_atomslicer.gcode",
        type=Path,
    )
    parser.add_argument(
        "--calibration-file",
        default=ROOT / "src/move_robot/config/ur16e_calibration.yaml",
        type=Path,
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Confirm real tool, bed grid directions and all nine physical contacts",
    )
    args = parser.parse_args(argv)
    try:
        if not args.approve:
            raise CalibrationError(
                "Inspect the contacts and grid directions, then use --approve"
            )
        source = args.input.expanduser().resolve()
        output = args.output.expanduser().resolve()
        mapped_path = output.with_suffix(".mapped_contacts.yaml")
        if output.exists() or mapped_path.exists() or source in (output, mapped_path):
            raise CalibrationError(
                "Choose new output paths; original measurements are preserved"
            )
        calibration_hash = yaml.safe_load(
            args.calibration_file.expanduser().read_text()
        )["kinematics"]["hash"]
        data = yaml.safe_load(source.read_text())
        mapped = map_probe(data, args.gcode.expanduser(), calibration_hash)
        result = fit_axisforge_bed(mapped)
        if result["max_3d_mm"] > 1.0 or result["max_surface_mm"] > 0.5:
            raise CalibrationError(
                f'Poor bed fit: max 3D {result["max_3d_mm"]:.3f} mm, '
                f'surface {result["max_surface_mm"]:.3f} mm; remeasure'
            )
        mapped["original_probe_file"] = str(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        with mapped_path.open("x") as stream:
            yaml.safe_dump(mapped, stream, sort_keys=False)
        return export_frame(
            [
                "--input",
                str(mapped_path),
                "--gcode",
                str(args.gcode.expanduser()),
                "--robot-calibration-hash",
                calibration_hash,
                "--output",
                str(output),
            ]
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"BED FRAME ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
