"""Read AtomSlicer motion feedrates with strict alignment to executable TCP poses.

The bridge includes the first annotated G-code point as a non-extruding
positioning target in /tcp_poses_with_travel. Its published poses are all
annotated waypoints. Each inter-pose motion uses the G-code feedrate of its
*destination* waypoint: waypoints[1:]. This preserves the first deposition
move, which must not be hidden inside the initial robot approach.

This module is ROS-independent, so geometry/feedrate pairing can be tested
without commanding a robot.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ANNOTATED_MOTION = re.compile(r"^G1\s+.*;\s*\(")
_FIELD = re.compile(
    r"(?:^|\s)([XYZEF])\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


@dataclass(frozen=True)
class ExtrusionOnlyEvent:
    """Standalone M83 G1 E command, anchored after an annotated TCP pose."""

    line_number: int
    after_pose_index: int
    delta_e_mm: float
    feedrate_mm_s: float


@dataclass(frozen=True)
class MotionTiming:
    """Speed limit for each *inter-pose* segment and its deposition status."""

    segment_feedrates_mm_s: np.ndarray
    segment_is_deposition: np.ndarray
    segment_extrusion_mm: np.ndarray
    extrusion_only_events: tuple[ExtrusionOnlyEvent, ...]
    deposition_waypoints: int
    travel_waypoints: int
    max_alignment_error_m: float


def load_motion_timing(
    gcode_path: str,
    pose_positions_m: np.ndarray,
    *,
    position_tolerance_m: float = 1e-7,
) -> MotionTiming:
    """Match annotated G-code waypoints exactly to published full TCP poses.

    Fail closed for missing/changed input, unexpected extrusion mode, missing
    feedrates or any ordering mismatch. Geometry is compared after the same
    bottom-centre normalisation performed by atomslicer_path_node.
    """
    path = Path(gcode_path).expanduser()
    annotated: list[tuple[float, float, float, float, float]] = []
    relative_extrusion = False
    absolute_xyz = True
    units_mm = True
    standalone: list[ExtrusionOnlyEvent] = []

    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            clean = line.split(";", 1)[0].strip()
            command = clean.split(maxsplit=1)[0].upper() if clean else ""
            if command == "G91":
                absolute_xyz = False
            elif command == "G90":
                absolute_xyz = True
            elif command == "G20":
                units_mm = False
            elif command == "G21":
                units_mm = True
            if relative_extrusion and command in ("G4", "G04"):
                raise ValueError(
                    f"Line {line_number}: G4 dwells are not supported in the annotated path"
                )
            if command == "G92" and any(
                axis in dict(_FIELD.findall(clean)) for axis in "XYZ"
            ):
                raise ValueError(f"Line {line_number}: G92 XYZ is not supported")
            if command == "M83":
                relative_extrusion = True
            elif command == "M82":
                relative_extrusion = False

            if not _ANNOTATED_MOTION.match(line):
                # Capture *only* extrusion-only G1 commands in the same M83
                # section as the model. The preamble's absolute-extrusion purge
                # line is not part of this AtomSlicer TCP motion trajectory.
                if relative_extrusion and command in ("G0", "G1"):
                    fields = dict(_FIELD.findall(clean))
                    if any(axis in fields for axis in "XYZ"):
                        raise ValueError(
                            f"Line {line_number}: unannotated spatial motion "
                            "cannot be aligned to the TCP trajectory"
                        )
                    if "E" in fields:
                        delta_e = float(fields["E"])
                        feedrate = float(fields.get("F", "nan"))
                        if (
                            not (math.isfinite(delta_e) and math.isfinite(feedrate))
                            or feedrate <= 0
                        ):
                            raise ValueError(
                                f"Line {line_number}: invalid standalone extrusion command"
                            )
                        if not annotated:
                            raise ValueError(
                                f"Line {line_number}: standalone extrusion before first TCP pose"
                            )
                        if delta_e != 0.0:
                            standalone.append(
                                ExtrusionOnlyEvent(
                                    line_number=line_number,
                                    after_pose_index=len(annotated) - 1,
                                    delta_e_mm=delta_e,
                                    feedrate_mm_s=feedrate / 60.0,
                                )
                            )
                continue
            if not relative_extrusion:
                raise ValueError(
                    f"Line {line_number}: annotated motion requires M83 relative extrusion"
                )
            if not absolute_xyz or not units_mm:
                raise ValueError(
                    f"Line {line_number}: annotated path requires G90 and G21"
                )

            fields = dict(_FIELD.findall(clean))
            if any(key not in fields for key in "XYZEF"):
                raise ValueError(
                    f"Line {line_number}: annotated motion must include X/Y/Z/E/F"
                )
            values = tuple(float(fields[key]) for key in "XYZEF")
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Line {line_number}: non-finite motion parameter")
            if values[4] <= 0.0 or values[3] < 0.0:
                raise ValueError(
                    f"Line {line_number}: invalid feedrate or negative extrusion"
                )
            annotated.append(values)

    positions = np.asarray(pose_positions_m, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("pose_positions_m must have shape (N, 3)")
    if not np.all(np.isfinite(positions)):
        raise ValueError("pose_positions_m contains non-finite positions")
    if len(annotated) < 3 or positions.shape[0] != len(annotated):
        raise ValueError(
            "Full-path count mismatch: expected one TCP pose per annotated "
            f"G-code waypoint (G-code={len(annotated)}, poses={positions.shape[0]}). "
            "Rebuild atomslicer_bridge and use /atomslicer/tcp_poses_with_travel."
        )

    data = np.asarray(annotated, dtype=float)
    xyz_mm = data[:, :3]
    # Exactly the AtomSlicer bridge's bottom-centre convention.
    origin_mm = np.array(
        [
            0.5 * (np.min(xyz_mm[:, 0]) + np.max(xyz_mm[:, 0])),
            0.5 * (np.min(xyz_mm[:, 1]) + np.max(xyz_mm[:, 1])),
            np.min(xyz_mm[:, 2]),
        ],
        dtype=float,
    )
    expected_positions = (xyz_mm - origin_mm) * 0.001
    alignment_error = float(np.max(np.abs(expected_positions - positions)))
    if alignment_error > position_tolerance_m:
        raise ValueError(
            "G-code/TCP pose alignment mismatch: "
            f"max error={alignment_error * 1000.0:.6f} mm, "
            f"tolerance={position_tolerance_m * 1000.0:.6f} mm. "
            "Check the AtomSlicer source, pose ordering and scaling."
        )

    # A segment from executable pose i-1 to pose i uses G-code motion i.
    # Includes the very first deposition segment after the E=0 positioning pose.
    segment_speed = data[1:, 4] / 60.0  # G-code F: mm/min -> mm/s
    is_deposition = data[1:, 3] > 0.0  # G-code M83: E is relative
    return MotionTiming(
        segment_feedrates_mm_s=segment_speed,
        segment_is_deposition=is_deposition,
        segment_extrusion_mm=data[1:, 3].copy(),
        extrusion_only_events=tuple(standalone),
        deposition_waypoints=int(np.count_nonzero(data[1:, 3] > 0.0)),
        travel_waypoints=int(np.count_nonzero(data[1:, 3] <= 0.0)),
        max_alignment_error_m=alignment_error,
    )
