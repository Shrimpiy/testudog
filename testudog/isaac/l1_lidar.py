"""Author the Unitree L1 as an Isaac Sim RTX ``OmniLidar`` prim.

The firing pattern is the analytic L1 scan from ``l1_scan`` (180 Hz mirror,
11 Hz core, 21600 effective points/s, 1 s period). It is encoded the same way
NVIDIA encodes non-rotary scanners (``omni.sensors.nv.lidar`` Blickfeld Cube 1
tutorial): a ``SOLID_STATE`` core with explicit per-emitter azimuth, elevation
and fire time. One 0.1 s frame is one emitter state; the ten states s001..s010
cycle once per frame (``stateResolutionStep = 1``), so consecutive frames
reproduce the real non-repetitive pattern rather than one frame repeated.

The prim must sit at the L1 point-cloud origin with the L1 axes: +Z out of the
dome, +X away from the cable outlet. ``install_l1`` places it at the MJCF
``lidar`` body origin with the ``imu`` site's axes (see there).
"""

import numpy as np
from pxr import Sdf

from testudog.isaac.l1_scan import L1, L1Spec, l1_scan_pattern

CORE = "omni:sensor:Core:"
STATE_API = "OmniSensorGenericLidarCoreEmitterStateAPI"


def l1_lidar_attributes(frame_rate_hz: float = 10.0, spec: L1Spec = L1) -> dict:
    """USD attribute values (name -> (Sdf type, value)) for the L1 OmniLidar."""
    pattern = l1_scan_pattern(frame_rate_hz, spec)
    frames, emitters = pattern.azimuth_deg.shape
    per_turn = round(
        spec.samples_per_mirror_turn * spec.effective_hz / spec.sampling_hz
    )
    lines = emitters // per_turn
    rate = round(frame_rate_hz)
    t = Sdf.ValueTypeNames
    attrs = {
        "omni:sensor:modelName": (t.String, "LidarCore"),
        "omni:sensor:modelVersion": (t.String, "0.0.0"),
        "omni:sensor:modelVendor": (t.String, "NVIDIA"),
        "omni:sensor:marketName": (t.String, "Unitree 4D LiDAR L1"),
        "omni:sensor:tickRate": (t.Float, float(rate)),
        CORE + "scanRateBaseHz": (t.UInt, rate),
        CORE + "patternFiringRateHz": (t.UInt, rate),
        CORE + "scanType": (t.Token, "SOLID_STATE"),
        CORE + "rayType": (t.Token, "IDEALIZED"),
        CORE + "accumulateOutputs": (t.Bool, True),
        CORE + "instantLidar": (t.Bool, False),
        CORE + "elementsCoordsType": (t.Token, "CARTESIAN"),
        CORE + "outputFrameOfReference": (t.Token, "SENSOR"),
        CORE + "nearRangeM": (t.Float, spec.near_range_m),
        CORE + "farRangeM": (t.Float, spec.far_range_m),
        CORE + "rangeCount": (t.UInt, 1),
        CORE + "rangesMinM": (t.FloatArray, [spec.near_range_m]),
        CORE + "rangesMaxM": (t.FloatArray, [spec.far_range_m]),
        CORE + "rangeAccuracyM": (t.Float, spec.range_accuracy_m),
        # Rays start at the mounting face, inside the housing mesh, and would hit
        # the dome (5-7 cm) that is a transparent window on the real sensor. The
        # core ignores geometry closer than rangeOffsetM: the 75 x 65 mm housing
        # envelope, sqrt(37.5^2 + 65^2) = 75 mm.
        CORE + "rangeOffsetM": (t.Float, spec.housing_clearance_m),
        CORE + "rangeResolutionM": (t.Float, spec.range_resolution_m),
        # Detection threshold. The spec (RM: 15 m at 10 %) assumes calibrated
        # target reflectivity, but plain USD scenes carry no non-visual
        # materials and the RTX fallback reflectance is low: with the spec
        # threshold ~88 % of rays inside a 3 m room drop out. Anchor 1 % at the
        # 30 m max range instead, so every surface inside the spec range returns.
        CORE + "minReflectance": (t.Float, 0.01),
        CORE + "minReflectionRangeM": (t.Float, spec.far_range_m),
        CORE + "waveLengthNm": (t.Float, spec.wavelength_nm),
        CORE + "maxReturns": (t.UInt, 1),
        # The core default (0.4 m) also discards every return closer than 0.4 m,
        # i.e. the floor right below a robot. The L1 is single-return with a
        # 0.05 m blind zone, so keep this below nearRangeM.
        CORE + "minDistBetweenEchosM": (t.Float, 0.01),
        CORE + "azimuthErrorStd": (t.Float, 0.0),
        CORE + "elevationErrorStd": (t.Float, 0.0),
        CORE + "numberOfEmitters": (t.UInt, emitters),
        CORE + "numberOfChannels": (t.UInt, emitters),
        CORE + "numLines": (t.UInt, lines),
        CORE + "numRaysPerLine": (t.UIntArray, [per_turn] * lines),
        CORE + "stateResolutionStep": (t.UInt, 1),
    }
    channel = list(range(1, emitters + 1))
    bank = [line for line in range(lines) for _ in range(per_turn)]
    for frame in range(frames):
        prefix = f"{CORE}emitterState:s{frame + 1:03d}:"
        # The solid-state core maps an authored azimuth A to the physical
        # direction -A (see the omni.sensors.nv.lidar Cube 1 tutorial).
        attrs[prefix + "azimuthDeg"] = (t.FloatArray, (-pattern.azimuth_deg[frame]).tolist())
        attrs[prefix + "elevationDeg"] = (t.FloatArray, pattern.elevation_deg[frame].tolist())
        attrs[prefix + "fireTimeNs"] = (
            t.UIntArray,
            np.round(pattern.fire_time_s[frame] * 1e9).astype(np.int64).tolist(),
        )
        attrs[prefix + "channelId"] = (t.UIntArray, channel)
        attrs[prefix + "rangeId"] = (t.UIntArray, [0] * emitters)
        attrs[prefix + "bank"] = (t.UIntArray, bank)
    return attrs


def author_l1_lidar(stage, path: str, frame_rate_hz: float = 10.0):
    """Define the OmniLidar prim at ``path`` (an identity child of the L1 frame)."""
    prim = stage.DefinePrim(path, "OmniLidar")
    prim.AddAppliedSchema("OmniSensorGenericLidarCoreAPI")
    attrs = l1_lidar_attributes(frame_rate_hz)
    states = sorted({name.split(":")[4] for name in attrs if ":emitterState:" in name})
    for state in states:
        prim.AddAppliedSchema(f"{STATE_API}:{state}")
    for name, (type_name, value) in attrs.items():
        prim.CreateAttribute(name, type_name).Set(value)
    return prim


def install_l1(stage, model, robot: dict, frame_rate_hz: float = 10.0) -> dict:
    """Add the L1 OmniLidar and its IMU to a robot from ``usd_robot.build_robot``.

    ``build_robot`` must have been called with ``skip_sites=("imu",)``; the IMU
    sensor prim takes the MJCF ``imu`` site's place and pose. Returns the
    ``lidar`` and ``imu`` prim paths. Needs a running Isaac Sim app.
    """
    from isaacsim.sensors.experimental.physics import IMU

    site = model.site("imu").id
    imu_path = robot["sites"]["imu"]
    IMU.create(
        imu_path,
        translations=[model.site_pos[site].tolist()],
        orientations=[model.site_quat[site].tolist()],
    )
    # Point-cloud origin: centre of the mounting face, the MJCF lidar body
    # origin. Point-cloud axes: parallel to the IMU axes (L1 manual), i.e. the
    # physical installation, not the CAD housing's 22.5 deg screw clocking.
    # Same +Z (mount normal: down, 10 deg forward), so only the yaw differs.
    lidar_path = robot["sites"]["lidar_frame"].rsplit("/", 1)[0] + "/L1"
    prim = author_l1_lidar(stage, lidar_path, frame_rate_hz)
    from pxr import Gf, UsdGeom

    w, x, y, z = (float(v) for v in model.site_quat[site])
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0, 0, 0))
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    return {"lidar": lidar_path, "imu": imu_path}


def start_l1_cloud(lidar_path: str, frame_rate_hz: float = 10.0):
    """Stream every L1 frame into a deque of (frame_id, xyz, intensity).

    ``xyz`` is (N, 3) in the L1 point-cloud frame, with invalid returns (inside
    the blind zone, or non-finite) removed. A Replicator writer is used rather
    than polling, so no frame is dropped or duplicated under multitick.
    Returns (deque, LidarSensor); keep the sensor alive.
    """
    from collections import deque

    import omni.replicator.core as rep
    from isaacsim.sensors.experimental.rtx import (
        Lidar,
        LidarSensor,
        parse_generic_model_output_data,
    )

    frames = deque()

    class L1CloudWriter(rep.Writer):
        def __init__(self):
            self.data_structure = "renderProduct"
            self.annotators = [rep.annotators.get("GenericModelOutput")]

        def write(self, data):
            for rp_data in data.get("renderProducts", {}).values():
                raw = rp_data.get("GenericModelOutput")
                if isinstance(raw, dict):
                    raw = raw.get("data")
                if raw is None:
                    continue
                gmo = parse_generic_model_output_data(raw)
                if gmo.numElements == 0:
                    continue
                # elementsCoordsType is authored CARTESIAN (see l1_lidar_attributes).
                xyz = np.stack((gmo.x, gmo.y, gmo.z), axis=1).astype(float)
                valid = np.isfinite(xyz).all(axis=1) & (
                    np.linalg.norm(xyz, axis=1) >= L1.near_range_m
                )
                intensity = np.asarray(gmo.scalar, dtype=float)
                frames.append((gmo.frameId, xyz[valid], intensity[valid]))

    rep.WriterRegistry.register(L1CloudWriter)
    sensor = LidarSensor(Lidar(lidar_path, tick_rate=frame_rate_hz), annotators=[])
    sensor.attach_writer("L1CloudWriter")
    return frames, sensor
