"""The real robot: twelve AK60-6 motors on SocketCAN, in MIT mode, plus an IMU.

A background thread runs the motor I/O at 200 Hz: every cycle it sends each motor the held
command and collects the replies. The controller's ``write`` only replaces the held command, so
the motors keep getting commands between policy steps, and a slow policy step never stalls the bus.
If no ``write`` arrives for ``COMMAND_TIMEOUT_S``, the thread switches every motor to damping by
itself.

    robot = CanRobot(Hardware.load(), imu=my_imu)  # opens can0 and can1
    robot.enable()  # motor mode on, first replies in, I/O thread running
    ...  controller loop: robot.read(), robot.write(command) ...
    robot.close()  # damping, then motor mode off

Bring the interfaces up first, at the AK60-6's 1 Mbit/s:
    sudo ip link set can0 up type can bitrate 1000000 && sudo ip link set can1 up type can bitrate 1000000

Nothing here replaces the hardware e-stop.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Protocol

import numpy as np

from testudog.onboard import ak60
from testudog.onboard.hardware import Hardware
from testudog.onboard.robot_io import ImuSample, MotorCommand, Sensors

IO_HZ = 200.0
COMMAND_TIMEOUT_S = 0.1  # five missed policy steps
LIMP_KD = 1.0  # the controller's DAMP_KD: joints move freely by hand but not fast
REPLY_WAIT_S = 0.003  # per cycle, after the last command is sent
LATENCY_WINDOW = 4000  # round trips kept per motor, 20 s at 200 Hz


class Bus(Protocol):
    def send(self, frame: ak60.Frame) -> None: ...

    def recv(self, timeout: float) -> ak60.Frame | None: ...

    def close(self) -> None: ...


class ImuSource(Protocol):
    def drain(self) -> list[ImuSample]:
        """Every sample since the last call: specific force at the base origin and rates, body axes.
        Run raw sensor data through ``imu_mount.RigidBodyImuCorrector`` to get there."""
        ...


class SocketCanBus:
    """One SocketCAN interface through python-can (installed on the robot only)."""

    def __init__(self, channel: str):
        import can  # noqa: PLC0415 - only the robot needs python-can

        self._can = can
        self._bus = can.Bus(interface="socketcan", channel=channel, receive_own_messages=False)

    def send(self, frame: ak60.Frame) -> None:
        self._bus.send(self._can.Message(arbitration_id=frame.can_id, data=frame.data, is_extended_id=False))

    def recv(self, timeout: float) -> ak60.Frame | None:
        message = self._bus.recv(timeout)
        if message is None or message.is_error_frame or message.is_remote_frame:
            return None
        return ak60.Frame(message.arbitration_id, bytes(message.data))

    def close(self) -> None:
        self._bus.shutdown()


class MotorError(RuntimeError):
    pass


class CanRobot:
    """``RobotIO`` for the real robot. ``buses`` maps interface name to bus; omitted, SocketCAN opens
    each interface ``hardware`` names. ``clock`` is for tests."""

    def __init__(self, hardware: Hardware, imu: ImuSource | None = None, buses: dict[str, Bus] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.hardware = hardware
        self.imu = imu
        self.clock = clock
        self.buses = buses if buses is not None else {name: SocketCanBus(name) for name in hardware.buses}
        n = len(hardware.joints)
        self._index = {(j.bus, j.motor_id): i for i, j in enumerate(hardware.joints)}
        self._by_bus = {bus: [i for i, j in enumerate(hardware.joints) if j.bus == bus] for bus in self.buses}
        self._direction = np.array([j.direction for j in hardware.joints], dtype=float)
        self._offset = np.array([j.offset for j in hardware.joints])

        self._lock = threading.Lock()
        self._motor_pos = np.full(n, np.nan)  # motor frame, as replied
        self._motor_vel = np.full(n, np.nan)
        self._motor_torque = np.full(n, np.nan)
        self._temp = np.full(n, np.nan)
        self._error = np.zeros(n, dtype=int)
        self._reply_time = np.full(n, -np.inf)
        self._sent_time = np.full(n, np.nan)
        self.round_trip = [deque(maxlen=LATENCY_WINDOW) for _ in range(n)]
        self.cycle_time: deque[float] = deque(maxlen=LATENCY_WINDOW)  # seconds spent in io_cycle
        self.cycle_period: deque[float] = deque(maxlen=LATENCY_WINDOW)  # between cycle starts
        self.unknown_replies = 0

        self._command = self._limp_command()
        self._command_time = -np.inf
        self._timed_out = True
        self._thread: threading.Thread | None = None
        self._running = False
        self.enabled = False

    # ------------------------------------------------------------------ RobotIO
    def read(self) -> Sensors:
        imu = self.imu.drain() if self.imu is not None else []
        with self._lock:
            q = self._direction * self._motor_pos + self._offset
            qd = self._direction * self._motor_vel
            age = self.clock() - self._reply_time.min()  # the stalest motor decides
            temp = self._temp.copy()
            error = self._error.copy()
        return Sensors(q, qd, imu, age=float(age), motor_temp=temp, motor_error=error)

    def write(self, command: MotorCommand) -> None:
        position = np.asarray(command.position, dtype=float)
        if not (np.isfinite(position).all() and np.isfinite(command.kp) and np.isfinite(command.kd)):
            command = self._limp_command()
        else:
            # Never past a joint limit, whoever asks.
            command = MotorCommand(np.clip(position, self.hardware.lower, self.hardware.upper), command.kp, command.kd)
        with self._lock:
            self._command = command
            self._command_time = self.clock()

    # ------------------------------------------------------------------ extras for bring-up
    @property
    def joint_torque(self) -> np.ndarray:
        with self._lock:
            return self._direction * self._motor_torque

    @property
    def motor_position(self) -> np.ndarray:
        """Raw motor-frame positions, before direction and offset; for calibration."""
        with self._lock:
            return self._motor_pos.copy()

    @property
    def command_timed_out(self) -> bool:
        return self._timed_out

    def latency_report(self) -> dict:
        def stats(values) -> dict:
            v = np.asarray(values) * 1000.0
            if v.size == 0:
                return {"n": 0}
            return {"n": int(v.size), "p50_ms": float(np.percentile(v, 50)), "p99_ms": float(np.percentile(v, 99)),
                    "max_ms": float(v.max())}

        with self._lock:
            return {
                "round_trip": {j.joint: stats(self.round_trip[i]) for i, j in enumerate(self.hardware.joints)},
                "cycle_time": stats(self.cycle_time),
                "cycle_period": stats(self.cycle_period),
                "unknown_replies": self.unknown_replies,
            }

    # ------------------------------------------------------------------ lifecycle
    def enable(self, timeout: float = 0.5, start_thread: bool = True) -> None:
        """Motor mode on, limp; raises MotorError naming every motor that did not answer."""
        self.write(self._limp_command())
        for bus_name, bus in self.buses.items():
            for i in self._by_bus[bus_name]:
                self._send(bus, i, ak60.ENTER_MOTOR_MODE)
        deadline = self.clock() + timeout
        while self.clock() < deadline and not np.isfinite(self._reply_time).all():
            self._receive_all(until=min(deadline, self.clock() + 0.01))
        missing = [j.joint for i, j in enumerate(self.hardware.joints) if not np.isfinite(self._reply_time[i])]
        if missing:
            self._exit_motor_mode()
            raise MotorError(f"no reply from {', '.join(missing)}: check wiring, power and hardware.json IDs")
        self.enabled = True
        if start_thread:
            self.start()

    def start(self, rate_hz: float = IO_HZ) -> None:
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, args=(1.0 / rate_hz,), name="can-io", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def close(self) -> None:
        """Damp for a moment, so a standing robot sinks instead of dropping, then motor mode off."""
        if self.enabled:
            self.write(self._limp_command())
            if self._thread is None:
                self.io_cycle()
            else:
                time.sleep(0.05)
        self.stop()
        if self.enabled:
            self._exit_motor_mode()
            self.enabled = False
        for bus in self.buses.values():
            bus.close()

    # ------------------------------------------------------------------ I/O
    def io_cycle(self) -> None:
        """One round: the held command to every motor, then its replies."""
        start = self.clock()
        with self._lock:
            command = self._command
            self._timed_out = start - self._command_time > COMMAND_TIMEOUT_S
            if self._timed_out:
                command = self._limp_command()
        motor_target = self._direction * (command.position - self._offset)
        frames = {i: ak60.pack_command(motor_target[i], 0.0, command.kp, command.kd, 0.0)
                  for i in range(len(self.hardware.joints))}
        # Interleave the buses so both carry traffic at once.
        queues = [list(self._by_bus[name]) for name in self.buses]
        names = list(self.buses)
        while any(queues):
            for name, queue in zip(names, queues):
                if queue:
                    i = queue.pop(0)
                    self._send(self.buses[name], i, frames[i])
        self._receive_all(until=self.clock() + REPLY_WAIT_S, stop_when_complete=start)
        with self._lock:
            self.cycle_time.append(self.clock() - start)

    def _run(self, period: float) -> None:
        next_start = self.clock()
        last_start = None
        while self._running:
            now = self.clock()
            if last_start is not None:
                self.cycle_period.append(now - last_start)
            last_start = now
            try:
                self.io_cycle()
            except Exception:  # noqa: BLE001 - a bus error must not kill the thread silently
                with self._lock:
                    self._reply_time[:] = -np.inf  # read() now reports stale replies: controller faults
            next_start += period
            delay = next_start - self.clock()
            if delay > 0:
                time.sleep(delay)
            else:
                next_start = self.clock()  # overran: do not try to catch up

    def _send(self, bus: Bus, i: int, data: bytes) -> None:
        self._sent_time[i] = self.clock()
        bus.send(ak60.Frame(self.hardware.joints[i].motor_id, data))

    def _receive_all(self, until: float, stop_when_complete: float | None = None) -> None:
        """Poll every bus until ``until``; with ``stop_when_complete``, stop early once every motor
        has replied after that time."""
        while self.clock() < until:
            got_any = False
            for name, bus in self.buses.items():
                frame = bus.recv(0.0002)
                if frame is not None:
                    got_any = True
                    self._handle(name, frame)
            if stop_when_complete is not None and (self._reply_time >= stop_when_complete).all():
                return
            if not got_any and stop_when_complete is None and np.isfinite(self._reply_time).all():
                return

    def _handle(self, bus_name: str, frame: ak60.Frame) -> None:
        if ak60.is_special(frame.data):
            return
        reply = ak60.unpack_reply(frame.data, self.hardware.temperature_offset_c)
        if reply is None:
            return
        i = self._index.get((bus_name, reply.motor_id))
        if i is None:
            self.unknown_replies += 1
            return
        now = self.clock()
        with self._lock:
            self._motor_pos[i] = reply.position
            self._motor_vel[i] = reply.velocity
            self._motor_torque[i] = reply.torque
            self._temp[i] = reply.temperature
            self._error[i] = reply.error
            if np.isfinite(self._sent_time[i]):
                self.round_trip[i].append(now - self._sent_time[i])
                self._sent_time[i] = np.nan
            self._reply_time[i] = now

    def _exit_motor_mode(self) -> None:
        for bus_name, bus in self.buses.items():
            for i in self._by_bus[bus_name]:
                self._send(bus, i, ak60.EXIT_MOTOR_MODE)

    def _limp_command(self) -> MotorCommand:
        # With kp 0 the position is ignored; the current angle keeps the command meaningful anyway.
        return MotorCommand(np.nan_to_num(self._direction * self._motor_pos + self._offset), 0.0, LIMP_KD)
