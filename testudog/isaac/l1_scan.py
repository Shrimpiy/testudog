"""Unitree L1 scan pattern, from the L1 user manual's parameter table.

The L1 is a two-motor mirror scanner. The high-speed motor spins a mirror at
180 Hz, sweeping the beam through a 180 degree arc in the plane that contains
the housing +Z axis: from the mounting plane on one side, over the zenith, down
to the mounting plane on the other side. The low-speed motor turns that whole
arc about +Z at 11 Hz. Together they cover the 360 x 90 degree hemisphere above
the mounting face, densest at the zenith (manual, "Effective FOV Range").

The ranging core samples at 43200 Hz, i.e. 240 samples per mirror turn. Only
the half turn that points out of the window is effective: 120 samples on the
arc, one every 1.5 degrees, 21600 effective points/s. 180 Hz and 11 Hz share
a 1 s period, so the pattern is non-repetitive within a second and repeats
exactly every second.

All angles are in the L1 point-cloud frame (unilidar SDK): origin at the centre
of the mounting face, +X opposite the cable outlet, +Z out of the dome. This is
the MJCF ``lidar`` body frame. Pure NumPy, so it can be tested without Isaac.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class L1Spec:
    sampling_hz: float = 43200.0  # "Sampling Frequency"
    effective_hz: float = 21600.0  # "Effective Frequency"
    mirror_hz: float = 180.0  # "Vertical Scanning Frequency"
    azimuth_hz: float = 11.0  # "Horizontal Scanning Frequency"
    near_range_m: float = 0.05  # "Near Blind Zone"
    far_range_m: float = 30.0  # "Max Range", L1 RM @ 90% reflectivity
    range_accuracy_m: float = 0.02  # "Measurement Accuracy", +/-
    range_resolution_m: float = 0.008  # "Measurement Resolution"
    wavelength_nm: float = 905.0
    imu_report_hz: float = 250.0  # "IMU Reporting Frequency"
    # 75 x 75 x 65 mm housing, origin at the centre of the mounting face.
    housing_clearance_m: float = float(np.hypot(0.0375, 0.065))
    # Not in the manual. Assumed: the core turns counter-clockwise seen from +Z.
    azimuth_direction: float = 1.0

    @property
    def samples_per_mirror_turn(self) -> int:
        return round(self.sampling_hz / self.mirror_hz)

    @property
    def pattern_period_s(self) -> float:
        # Smallest T with integer turns of both motors.
        return float(np.lcm(int(self.mirror_hz), int(self.azimuth_hz))) / (
            self.mirror_hz * self.azimuth_hz
        )


L1 = L1Spec()


@dataclass(frozen=True)
class ScanPattern:
    """One period of the scan, split into equal frames.

    Arrays are (frames, points_per_frame). ``fire_time_s`` is relative to the
    start of each frame. Elevation is measured up from the mounting plane.
    """

    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    fire_time_s: np.ndarray
    frame_rate_hz: float

    @property
    def directions(self) -> np.ndarray:
        az = np.deg2rad(self.azimuth_deg)
        el = np.deg2rad(self.elevation_deg)
        return np.stack(
            (np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1
        )


def l1_scan_pattern(frame_rate_hz: float = 10.0, spec: L1Spec = L1) -> ScanPattern:
    """Every effective L1 sample in one pattern period, split into frames."""
    period = spec.pattern_period_s
    frames = period * frame_rate_hz
    if not np.isclose(frames, round(frames)):
        raise ValueError("frame_rate_hz must divide the 1 s pattern period")
    frames = round(frames)
    per_turn = spec.samples_per_mirror_turn
    effective_per_turn = round(per_turn * spec.effective_hz / spec.sampling_hz)
    turns = round(period * spec.mirror_hz)

    sample = np.arange(turns * per_turn)
    turn, index = np.divmod(sample, per_turn)
    keep = index < effective_per_turn
    turn, index = turn[keep], index[keep]
    # Centre each sample in its 1.5 degree bin, so none lies exactly on the plane.
    mirror_deg = (index + 0.5) * 360.0 / per_turn
    t = (turn * per_turn + index) / spec.sampling_hz

    core_deg = spec.azimuth_direction * 360.0 * spec.azimuth_hz * t
    over_top = mirror_deg > 90.0
    elevation = np.where(over_top, 180.0 - mirror_deg, mirror_deg)
    azimuth = np.mod(core_deg + np.where(over_top, 180.0, 0.0) + 180.0, 360.0) - 180.0

    frame_s = 1.0 / frame_rate_hz
    frame = np.floor(t * frame_rate_hz + 1e-9)
    shape = (frames, -1)
    return ScanPattern(
        azimuth_deg=azimuth.reshape(shape),
        elevation_deg=elevation.reshape(shape),
        fire_time_s=np.maximum(t - frame * frame_s, 0.0).reshape(shape),
        frame_rate_hz=frame_rate_hz,
    )
