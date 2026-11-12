#!/usr/bin/env python3
"""Reproduce the original printer's G-code-to-UR-base placement for AtomSlicer.

The original ur_master.launch.py configures gcode_interpreter.py with bed
centering and XYZ offsets. The AtomSlicer bridge instead publishes positions
relative to the *bottom-centre of the annotated part*. This helper computes
base -> print_frame such that both pipelines command the same XYZ positions.

No nozzle/flange geometry is inferred or added: the original implementation
had no distinct nozzle-tip transform. This is a frame placement helper, not
an end-effector calibration utility.
"""

from __future__ import annotations

import argparse
import ast
import math
import os
from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parent
LEGACY_LAUNCH = REPO_ROOT / "src/move_robot/launch/ur_master.launch.py"
LEGACY_INTERPRETER = REPO_ROOT / "src/move_robot/move_robot/gcode_interpreter.py"
DEFAULT_GCODE = REPO_ROOT / "generated/atomslicer/hemisphere.gcode"

# Match the same annotated G1 XYZ waypoints that atomslicer_path_node.cpp reads.
# G-code preamble, purge lines, and E-only commands are not print-path points.
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
XYZ_MOVE = re.compile(
    rf"^G1\s+X(?P<x>{NUMBER})\s+Y(?P<y>{NUMBER})\s+Z(?P<z>{NUMBER})(?=\s|$)"
)
ANNOTATED_NORMAL = re.compile(
    rf";\s*\(\s*{NUMBER}\s*,\s*{NUMBER}\s*,\s*{NUMBER}\s*\)"
)


def read_legacy_settings(launch_file: Path, interpreter_file: Path) -> dict:
    """Read actual legacy launch literals and bed-centering constants.

    Reject unexpected source changes rather than silently drifting from the
    original, validated printing configuration.
    """
    tree = ast.parse(launch_file.read_text(encoding="utf-8"))
    required = {"x_offset", "y_offset", "z_offset", "origin_at_center", "wrist_angle"}
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        fields = {}
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if key.value in required:
                    fields[key.value] = ast.literal_eval(value)
        if required <= fields.keys():
            matches.append(fields)
    if len(matches) != 1:
        raise ValueError("Expected exactly one legacy print-configuration dictionary")

    result = matches[0]
    for name in ("x_offset", "y_offset", "z_offset", "wrist_angle"):
        if isinstance(result[name], bool) or not isinstance(result[name], (int, float)):
            raise ValueError(f"Invalid legacy setting: {name}")
        if not math.isfinite(float(result[name])):
            raise ValueError(f"Nonfinite legacy setting: {name}")
    if not isinstance(result["origin_at_center"], bool):
        raise ValueError("origin_at_center must be a boolean")

    if result["origin_at_center"]:
        # The unchanged gcode_interpreter adds half the bed size to both
        # offsets (235.0/2 in the original code). Extract these quantities
        # rather than maintain an independent duplicated bed-size setting.
        source = interpreter_file.read_text(encoding="utf-8")
        for axis in ("X", "Y"):
            pattern = rf"self\.{axis}_OFFSET\s*\+=\s*({NUMBER})\s*/\s*({NUMBER})"
            found = re.findall(pattern, source)
            if len(found) != 1:
                raise ValueError(f"Cannot establish legacy {axis} bed-centering expression")
            numerator, denominator = (float(item) for item in found[0])
            if denominator == 0 or not all(map(math.isfinite, (numerator, denominator))):
                raise ValueError(f"Invalid {axis} bed-centering expression")
            result[f"{axis.lower()}_effective"] = float(result[f"{axis.lower()}_offset"]) + numerator / denominator
    else:
        for axis in ("x", "y"):
            result[f"{axis}_effective"] = float(result[f"{axis}_offset"])
    return result


def read_annotated_bounds(gcode_file: Path) -> tuple[tuple[float, float, float], int]:
    """Return the identical raw XYZ bottom-centre used by AtomSlicer bridge (mm)."""
    minima = [math.inf] * 3
    maxima = [-math.inf] * 3
    count = 0
    with gcode_file.open(encoding="utf-8") as gcode:
        for line in gcode:
            if not line.startswith("G1 ") or ANNOTATED_NORMAL.search(line) is None:
                continue
            match = XYZ_MOVE.match(line)
            if match is None:
                continue
            coords = [float(match.group(axis)) for axis in ("x", "y", "z")]
            if not all(map(math.isfinite, coords)):
                raise ValueError("Annotated G-code contains a nonfinite XYZ coordinate")
            count += 1
            for i, coordinate in enumerate(coords):
                minima[i] = min(minima[i], coordinate)
                maxima[i] = max(maxima[i], coordinate)
    if count == 0:
        raise ValueError("G-code has no annotated AtomSlicer XYZ waypoints")
    return ((minima[0] + maxima[0]) / 2.0,
            (minima[1] + maxima[1]) / 2.0,
            minima[2]), count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gcode", type=Path, default=DEFAULT_GCODE,
                        help="Annotated AtomSlicer G-code (default: generated/atomslicer/hemisphere.gcode)")
    parser.add_argument("--publish", action="store_true",
                        help="Run the static TF publisher instead of only printing the calculated values")
    args = parser.parse_args()

    try:
        legacy = read_legacy_settings(LEGACY_LAUNCH, LEGACY_INTERPRETER)
        (cx, cy, min_z), count = read_annotated_bounds(args.gcode)
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"ERROR: Cannot establish legacy-equivalent print_frame: {exc}", file=sys.stderr)
        return 1

    # Original commands XYZ_Gcode + effective legacy offsets, all in mm.
    # AtomSlicer publishes XYZ_Gcode - (cx,cy,min_z) in print_frame.
    # Hence base->print_frame = effective offset + (cx,cy,min_z).
    translation_m = (
        (legacy["x_effective"] + cx) / 1000.0,
        (legacy["y_effective"] + cy) / 1000.0,
        (float(legacy["z_offset"]) + min_z) / 1000.0,
    )
    print(f"Legacy config: {LEGACY_LAUNCH}")
    print(f"Annotated G-code: {args.gcode} ({count} poses)")
    print(f"AtomSlicer raw bottom-centre [mm]: ({cx:.9f}, {cy:.9f}, {min_z:.9f})")
    print(f"Legacy effective XYZ offsets [mm]: "
          f"({legacy['x_effective']:.6f}, {legacy['y_effective']:.6f}, "
          f"{float(legacy['z_offset']):.6f})")
    print("Parent=base  Child=print_frame  Rotation RPY=(0, 0, 0)")
    print("Translation [m]: " + ", ".join(f"{v:+.9f}" for v in translation_m))
    print("Translational tool offset: unchanged (no separate offset in original)")

    ros_args = [
        "ros2", "run", "tf2_ros", "static_transform_publisher",
        "--x", f"{translation_m[0]:.12f}",
        "--y", f"{translation_m[1]:.12f}",
        "--z", f"{translation_m[2]:.12f}",
        "--roll", "0", "--pitch", "0", "--yaw", "0",
        "--frame-id", "base", "--child-frame-id", "print_frame",
    ]
    print("Command: " + " ".join(ros_args), flush=True)
    if args.publish:
        try:
            os.execvp(ros_args[0], ros_args)
        except OSError as exc:
            print(f"ERROR: Failed to run ROS 2 static TF publisher: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
