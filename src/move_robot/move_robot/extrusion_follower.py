"""Signed schedule interpolation and held-command accounting, independent of ROS."""

import bisect
import math


def bounded_progress(latest, age, rate, times, previous=None):
    """Predict within the confirmed interval, retaining a monotone sample clock.

    A speed-slider pause must not move time backwards. Prediction must never
    start a prime or deposition interval before feedback confirms its start.
    """
    end = min(len(times) - 1, bisect.bisect_right(times, latest))
    boundary = math.nextafter(times[end], -math.inf)
    predicted = min(latest + max(0.0, min(age, 0.05)) * rate, boundary)
    return min(
        times[-1], max(latest, predicted, previous if previous is not None else 0.0)
    )


class StepFollower:
    def __init__(self, times, steps, period=0.02, max_speed=2000.0):
        self.times, self.steps = list(times), list(steps)
        self.period, self.max_speed = period, max_speed
        self.commanded = 0.0
        self.speed = 0.0
        self.last_wall = None
        self.last_progress = None

    def position(self, progress):
        progress = min(max(0.0, progress), self.times[-1])
        i = min(len(self.times) - 2, bisect.bisect_right(self.times, progress) - 1)
        fraction = (progress - self.times[i]) / (self.times[i + 1] - self.times[i])
        return self.steps[i] + fraction * (self.steps[i + 1] - self.steps[i])

    def halt(self, wall):
        if self.last_wall is not None:
            # Beyond 300 ms, the firmware watchdog is expected to stop pulses.
            # This remains a command estimate, never an encoder measurement.
            self.commanded += self.speed * max(0.0, min(0.3, wall - self.last_wall))
        self.speed = 0.0
        self.last_wall = self.last_progress = None

    def update(self, progress, wall, phase_rate):
        if (
            not all(math.isfinite(v) for v in (progress, wall, phase_rate))
            or not 0 <= phase_rate <= 1
        ):
            raise ValueError("Invalid extrusion clock/rate")
        if self.last_wall is None:
            self.last_wall, self.last_progress = wall, progress
            return 0.0
        dt = wall - self.last_wall
        if dt <= 0:
            return self.speed
        if dt > 0.25 or progress < self.last_progress - 0.001:
            raise ValueError("Extrusion timer/phase discontinuity")
        if progress - self.last_progress > 2 * dt + 0.1:
            raise ValueError("Controller progress jumped unexpectedly")
        self.commanded += self.speed * dt
        i = min(len(self.times) - 2, bisect.bisect_right(self.times, progress) - 1)
        slope = (self.steps[i + 1] - self.steps[i]) / (
            self.times[i + 1] - self.times[i]
        )
        speed = 0.0
        # Never compensate missed material during travel, pause, or after the end.
        if phase_rate > 0 and slope != 0 and progress < self.times[-1]:
            next_phase = min(progress + phase_rate * self.period, self.times[i + 1])
            error = self.position(progress) - self.commanded
            if abs(error) > max(1.0, abs(slope) * 0.25):
                raise ValueError(
                    f"Extrusion tracking error exceeds 250 ms of material "
                    f"at {progress:.6f} s: {error:.3f} steps, slope {slope:.3f} steps/s"
                )
            feed_forward = (
                self.position(next_phase) - self.position(progress)
            ) / self.period
            # Spread phase/serial-timer correction over 100 ms instead of
            # converting a 50 ms feedback update into a one-tick speed spike.
            horizon = min(
                0.1, max(self.period, (self.times[i + 1] - progress) / phase_rate)
            )
            speed = feed_forward + error / horizon
            # Do not reverse just to correct a small overshoot in a print interval.
            speed = math.copysign(max(0.0, speed * math.copysign(1.0, slope)), slope)
        if not math.isfinite(speed) or abs(speed) > self.max_speed:
            raise ValueError(f"Invalid stepper speed: {speed:.3f} steps/s")
        self.last_wall, self.last_progress, self.speed = wall, progress, speed
        return speed
