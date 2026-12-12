"""Read the bottom-centre and waypoint count used by the AtomSlicer bridge."""

import math
from pathlib import Path
import re

# Match the same annotated G1 XYZ waypoints that atomslicer_path_node.cpp reads.
# G-code preamble, purge lines, and E-only commands are not print-path points.
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
XYZ_MOVE = re.compile(
    rf"^G1\s+X(?P<x>{NUMBER})\s+Y(?P<y>{NUMBER})\s+Z(?P<z>{NUMBER})(?=\s|$)"
)
ANNOTATED_NORMAL = re.compile(rf";\s*\(\s*{NUMBER}\s*,\s*{NUMBER}\s*,\s*{NUMBER}\s*\)")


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
    return (
        (minima[0] + maxima[0]) / 2.0,
        (minima[1] + maxima[1]) / 2.0,
        minima[2],
    ), count
