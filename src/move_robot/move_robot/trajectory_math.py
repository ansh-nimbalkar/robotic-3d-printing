"""ROS-independent interpolation bounds and controller phase reconstruction."""

import math
import numpy as np


def cubic(q0, q1, v0, v1, duration, fraction):
    a = 2 * q0 - 2 * q1 + duration * (v0 + v1)
    b = -3 * q0 + 3 * q1 - duration * (2 * v0 + v1)
    c = duration * v0
    u = fraction
    return ((a * u + b) * u + c) * u + q0


def cubic_bounds(q, velocities, times):
    """Exact per-joint position bounds and velocity/acceleration peaks."""
    q, v, t = np.asarray(q), np.asarray(velocities), np.asarray(times)
    dt = np.diff(t)[:, None]
    if q.shape != v.shape or q.shape[1:] != (6,) or len(t) != len(q):
        raise ValueError("Malformed trajectory arrays")
    if not all(np.all(np.isfinite(x)) for x in (q, v, t)) or np.any(dt < 0.002 - 1e-8):
        raise ValueError("Trajectory must be finite with intervals >= 2 ms")
    a = 2 * q[:-1] - 2 * q[1:] + dt * (v[:-1] + v[1:])
    b = -3 * q[:-1] + 3 * q[1:] - dt * (2 * v[:-1] + v[1:])
    c = dt * v[:-1]
    low, high = np.minimum(q[:-1], q[1:]), np.maximum(q[:-1], q[1:])
    # dq/du = 3a*u² + 2b*u + c; roots locate position extrema.
    disc = np.maximum(0.0, 4 * b * b - 12 * a * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        roots = [
            (-2 * b + np.sqrt(disc)) / (6 * a),
            (-2 * b - np.sqrt(disc)) / (6 * a),
            -c / (2 * b),
        ]
    for j, u in enumerate(roots):
        valid = (
            (u > 0)
            & (u < 1)
            & (
                (np.abs(a) > 1e-14) & (4 * b * b - 12 * a * c >= 0)
                if j < 2
                else (np.abs(a) <= 1e-14) & (np.abs(b) > 1e-14)
            )
        )
        u = np.where(valid, u, 0.0)
        x = ((a * u + b) * u + c) * u + q[:-1]
        low, high = np.minimum(low, x), np.maximum(high, x)
    accel0, accel1 = 2 * b / dt**2, (6 * a + 2 * b) / dt**2
    with np.errstate(divide="ignore", invalid="ignore"):
        u = -b / (3 * a)
    u = np.where((u > 0) & (u < 1) & np.isfinite(u), u, 0.0)
    interior_v = (3 * a * u * u + 2 * b * u + c) / dt
    peak_v = np.max(np.abs(np.vstack([v, interior_v])), axis=0)
    peak_a = np.max(np.abs(np.vstack([accel0, accel1])), axis=0)
    return low.min(axis=0), high.max(axis=0), peak_v, peak_a


class ControllerPhase:
    """Recover continuous phase from desired joint positions, not knot timestamps.

    Humble controllers can label an interpolated point with the next knot time.
    On moving segments, invert the known monotone joint cubic. On stationary
    segments, integrate fresh controller speed scaling and clamp to that segment.
    """

    def __init__(self, times, positions, velocities):
        self.t = np.asarray(times, dtype=float)
        self.q, self.v = np.asarray(positions), np.asarray(velocities)
        self.progress = 0.0
        self.stamp = None

    def sample(self, stamp, desired_time, desired_q, scaling=1.0):
        if (
            not all(math.isfinite(x) for x in (stamp, desired_time, scaling))
            or not 0 <= scaling <= 1
        ):
            raise ValueError("Invalid controller clock/scaling")
        dt = 0.0 if self.stamp is None else stamp - self.stamp
        if dt < -1e-6 or dt > 0.5:
            raise ValueError("Controller feedback clock discontinuity")
        # Index of the segment ending at the controller's reported next knot.
        end = max(
            1, min(len(self.t) - 1, int(np.searchsorted(self.t, desired_time - 1e-7)))
        )
        start = end - 1
        q = np.asarray(desired_q, dtype=float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("Invalid controller desired joint positions")
        delta = self.q[end] - self.q[start]
        joint = int(np.argmax(np.abs(delta)))
        if abs(delta[joint]) > 1e-7:
            lo, hi = 0.0, 1.0
            for _ in range(30):
                mid = (lo + hi) / 2
                value = cubic(
                    self.q[start, joint],
                    self.q[end, joint],
                    self.v[start, joint],
                    self.v[end, joint],
                    self.t[end] - self.t[start],
                    mid,
                )
                if (value < q[joint]) == (delta[joint] > 0):
                    lo = mid
                else:
                    hi = mid
            phase = self.t[start] + (lo + hi) / 2 * (self.t[end] - self.t[start])
            expected = cubic(
                self.q[start],
                self.q[end],
                self.v[start],
                self.v[end],
                self.t[end] - self.t[start],
                (lo + hi) / 2,
            )
            if np.max(np.abs(expected - q)) > 0.005:
                raise ValueError(
                    "Controller desired position does not match submitted trajectory"
                )
        else:
            phase = np.clip(
                self.progress + max(0.0, dt) * scaling, self.t[start], self.t[end]
            )
        if (
            phase < self.progress - 0.002
            or phase - self.progress > 2 * max(0.0, dt) + 0.1
        ):
            raise ValueError("Controller phase jumped unexpectedly")
        self.progress = max(self.progress, float(phase))
        self.stamp = stamp
        return self.progress
