"""The height map from the perception process to the control loop: one UDP datagram per scan.

Localhost only. The control loop never waits on it: ``UdpMapSource.latest`` drains what has
arrived and returns the newest frame, with its age from the lidar timestamp, so the
controller's 500 ms map-age fault works as it does in ``onboard.controller``.

Timestamps are ``time.monotonic()`` seconds, which on Linux is one clock for every process.
"""

from __future__ import annotations

import socket
import struct
import time

import numpy as np

from testudog.onboard.contract import SCAN
from testudog.onboard.robot_io import FixedFlatMap, MapFrame

PORT = 27493
MAGIC = b"TDHM"
NUM_CELLS = SCAN.stop - SCAN.start
HEADER = struct.Struct("<4sIdf")  # magic, sequence, lidar stamp (monotonic s), coverage
PACKET_SIZE = HEADER.size + 4 * NUM_CELLS


def pack(seq: int, stamp: float, coverage: float, scan: np.ndarray) -> bytes:
    scan = np.asarray(scan, dtype="<f4")
    if scan.shape != (NUM_CELLS,):
        raise ValueError(f"scan must have {NUM_CELLS} cells, got {scan.shape}")
    return HEADER.pack(MAGIC, seq & 0xFFFFFFFF, stamp, coverage) + scan.tobytes()


def unpack(packet: bytes) -> tuple[int, float, float, np.ndarray] | None:
    if len(packet) != PACKET_SIZE:
        return None
    magic, seq, stamp, coverage = HEADER.unpack_from(packet)
    if magic != MAGIC:
        return None
    scan = np.frombuffer(packet, dtype="<f4", offset=HEADER.size).astype(float)
    return seq, stamp, coverage, scan


class UdpMapSender:
    """Perception side."""

    def __init__(self, host: str = "127.0.0.1", port: int = PORT):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def send(self, scan: np.ndarray, stamp: float, coverage: float = 1.0) -> None:
        self.seq += 1
        self.sock.sendto(pack(self.seq, stamp, coverage, scan), self.addr)

    def close(self) -> None:
        self.sock.close()


class UdpMapSource:
    """Control-loop side; an ``onboard.robot_io.MapSource``.

    Until the first frame arrives it returns a flat floor with infinite age, so walking
    on the map faults at once instead of trusting a map that does not exist.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = PORT, clock=time.monotonic):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.clock = clock
        self.scan = FixedFlatMap().latest().scan
        self.stamp = -np.inf
        self.seq = -1
        self.coverage = 0.0

    def latest(self) -> MapFrame:
        while True:
            try:
                packet = self.sock.recv(PACKET_SIZE + 1)
            except BlockingIOError:
                break
            frame = unpack(packet)
            if frame is None:
                continue
            seq, stamp, coverage, scan = frame
            if stamp >= self.stamp:  # UDP on localhost keeps order, but never go back in time
                self.seq, self.stamp, self.coverage, self.scan = seq, stamp, coverage, scan
        return MapFrame(self.scan.copy(), self.clock() - self.stamp)

    def close(self) -> None:
        self.sock.close()
