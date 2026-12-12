"""Stable trajectory identity and atomic JSON manifests; no ROS imports."""

import hashlib
import json
from pathlib import Path
import os
import tempfile


def trajectory_id(trajectory):
    order = sorted(
        range(len(trajectory.joint_names)), key=trajectory.joint_names.__getitem__
    )
    rows = [
        [
            p.time_from_start.sec,
            p.time_from_start.nanosec,
            *[round(float(p.positions[i]), 10) for i in order],
            *[round(float(p.velocities[i]), 10) for i in order],
        ]
        for p in trajectory.points
    ]
    return hashlib.sha256(
        json.dumps(
            [sorted(trajectory.joint_names), rows],
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def atomic_json(path, data):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
